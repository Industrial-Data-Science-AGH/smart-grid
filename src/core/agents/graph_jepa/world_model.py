"""Unified Action-Conditioned Graph-JEPA World Model with SIGReg and control heads."""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F

from .encoder import GraphEncoderConfig, GridGraphEncoder
from .predictor import LatentGraphPredictor, PredictorConfig
from .sigreg import SIGRegLoss, latent_health_metrics


@dataclass(frozen=True)
class GraphJEPAConfig:
    """Top-level configuration for :class:`GraphJEPAWorldModel`."""

    encoder: GraphEncoderConfig = field(default_factory=GraphEncoderConfig)
    predictor: PredictorConfig = field(default_factory=PredictorConfig)
    num_actions: int = 50
    head_hidden_dim: int = 128

    # Loss weights
    lambda_sigreg: float = 0.025
    beta_node_pred: float = 0.25
    gamma_horizon: float = 0.9
    lambda_reward: float = 1.0
    lambda_done: float = 1.0
    lambda_risk: float = 5.0
    rho_huber_beta: float = 0.05
    done_pos_weight: float = 10.0

    # SIGReg settings
    sigreg_slices: int = 256
    sigreg_points: int = 17
    sigreg_t_max: float = 3.0


class GraphJEPAWorldModel(nn.Module):
    """Action-Conditioned Graph-JEPA World Model for power grid dynamics & control.

    Jointly trains:
    - :class:`GridGraphEncoder` mapping dynamic busbar graphs to ``(H_t, z_t)``
    - :class:`LatentGraphPredictor` unrolling latent transitions under graph-aligned actions
    - :class:`SIGRegLoss` preventing collapse by shaping ``z`` toward ``N(0, I)``
    - Auxiliary physical heads: step reward, blackout (done) logit, thermal risk
      (``max_rho`` & fraction of overloaded lines)
    - Control heads: prior policy logits ``pi(a | z)`` and twin value/Q heads for
      latent MPC terminal bootstrapping and RL fine-tuning
    """

    def __init__(self, cfg: GraphJEPAConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or GraphJEPAConfig()

        # Keep predictor dimensions aligned with encoder and action space
        pred_cfg = PredictorConfig(
            d_model=self.cfg.encoder.d_model,
            latent_dim=self.cfg.encoder.latent_dim,
            action_node_dim=self.cfg.predictor.action_node_dim,
            num_actions=self.cfg.num_actions,
            use_action_id_embed=self.cfg.predictor.use_action_id_embed,
            n_heads=self.cfg.predictor.n_heads,
            n_layers=self.cfg.predictor.n_layers,
            mlp_ratio=self.cfg.predictor.mlp_ratio,
            dropout=self.cfg.predictor.dropout,
        )

        self.encoder = GridGraphEncoder(self.cfg.encoder)
        self.predictor = LatentGraphPredictor(pred_cfg)
        self.sigreg = SIGRegLoss(
            num_slices=self.cfg.sigreg_slices,
            num_integration_points=self.cfg.sigreg_points,
            t_max=self.cfg.sigreg_t_max,
        )

        ld = self.cfg.encoder.latent_dim
        hd = self.cfg.head_hidden_dim

        # Auxiliary physical heads on predicted next latent z_{t+k}
        self.reward_head = nn.Sequential(
            nn.Linear(ld, hd),
            nn.SiLU(),
            nn.Linear(hd, 1),
        )
        self.done_head = nn.Sequential(
            nn.Linear(ld, hd),
            nn.SiLU(),
            nn.Linear(hd, 1),
        )
        # Predicts [max_rho (>=0), overloaded_line_fraction in [0, 1]]
        self.risk_head = nn.Sequential(
            nn.Linear(ld, hd),
            nn.SiLU(),
            nn.Linear(hd, 2),
        )

        # Control heads (policy prior & twin state-value critics for MPC / RL)
        self.policy_head = nn.Sequential(
            nn.Linear(ld, hd),
            nn.SiLU(),
            nn.Linear(hd, self.cfg.num_actions),
        )
        self.value_head_1 = nn.Sequential(
            nn.Linear(ld, hd),
            nn.SiLU(),
            nn.Linear(hd, 1),
        )
        self.value_head_2 = nn.Sequential(
            nn.Linear(ld, hd),
            nn.SiLU(),
            nn.Linear(hd, 1),
        )

    def encode(
        self,
        node_features: torch.Tensor,
        edge_features: torch.Tensor,
        edge_mask: torch.Tensor,
        node_mask: torch.Tensor | None = None,
        return_attn: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor] | None]:
        return self.encoder(
            node_features,
            edge_features,
            edge_mask,
            node_mask=node_mask,
            return_attn=return_attn,
        )

    def predict_aux(self, z: torch.Tensor) -> dict[str, torch.Tensor]:
        """Predict reward, done logit, max_rho, and overload fraction from latent ``z``."""
        reward = self.reward_head(z).squeeze(-1)
        done_logit = self.done_head(z).squeeze(-1)
        risk_raw = self.risk_head(z)
        max_rho = F.softplus(risk_raw[..., 0])
        overload_frac = torch.sigmoid(risk_raw[..., 1])
        return {
            "reward": reward,
            "done_logit": done_logit,
            "max_rho": max_rho,
            "overload_frac": overload_frac,
        }

    def policy_and_value(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return policy logits ``(B, A)`` and conservative min-twin value ``(B,)``."""
        logits = self.policy_head(z)
        v1 = self.value_head_1(z).squeeze(-1)
        v2 = self.value_head_2(z).squeeze(-1)
        return logits, torch.minimum(v1, v2)

    def compute_world_model_loss(
        self,
        node_seq: torch.Tensor,
        edge_seq: torch.Tensor,
        edge_mask_seq: torch.Tensor,
        action_node_seq: torch.Tensor,
        action_id_seq: torch.Tensor,
        reward_seq: torch.Tensor,
        done_seq: torch.Tensor,
        max_rho_seq: torch.Tensor,
        overload_frac_seq: torch.Tensor,
        valid_step_mask: torch.Tensor | None = None,
        node_mask: torch.Tensor | None = None,
        init_max_rho: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Compute multi-step Graph-JEPA + SIGReg + physical auxiliary loss.

        Expected sequence shapes (``B`` = batch size, ``K`` = rollout horizon):
        - ``node_seq``: ``(B, K + 1, N, D_node)`` (states ``t, t+1, ..., t+K``)
        - ``edge_seq``: ``(B, K + 1, N, N, D_edge)``
        - ``edge_mask_seq``: ``(B, K + 1, N, N)`` bool
        - ``action_node_seq``: ``(B, K, N, D_act_node)`` (actions ``t, ..., t+K-1``)
        - ``action_id_seq``: ``(B, K)`` long
        - ``reward_seq``, ``done_seq``, ``max_rho_seq``, ``overload_frac_seq``:
          ``(B, K)`` float targets for transitions ``t -> t+1, ..., t+K-1 -> t+K``
        - ``valid_step_mask``: Optional ``(B, K)`` float/bool mask (``0`` after episode done)
        """
        bsz, seq_len, n_nodes, _ = node_seq.shape
        horizon = seq_len - 1
        if horizon < 1:
            raise ValueError(f"Sequence length must be >= 2 (K >= 1), got {seq_len}")

        # 1. Encode all states t..t+K in one batched pass
        flat_nodes = node_seq.reshape(bsz * seq_len, n_nodes, -1)
        flat_edges = edge_seq.reshape(bsz * seq_len, n_nodes, n_nodes, -1)
        flat_emask = edge_mask_seq.reshape(bsz * seq_len, n_nodes, n_nodes)
        flat_nmask = (
            node_mask.unsqueeze(1).expand(bsz, seq_len, n_nodes).reshape(bsz * seq_len, n_nodes)
            if node_mask is not None
            else None
        )

        h_all, z_all, _ = self.encode(flat_nodes, flat_edges, flat_emask, node_mask=flat_nmask)
        h_all = h_all.reshape(bsz, seq_len, n_nodes, -1)
        z_all = z_all.reshape(bsz, seq_len, -1)

        h_0 = h_all[:, 0]
        z_0 = z_all[:, 0]
        h_targets = h_all[:, 1:]  # (B, K, N, d)
        z_targets = z_all[:, 1:]  # (B, K, ld)

        # 2. Autoregressive K-step rollout in latent space
        h_preds, z_preds = self.predictor.rollout(
            h_0,
            z_0,
            action_node_seq,
            action_id_seq=action_id_seq,
            node_mask=node_mask,
        )

        # 3. Horizon discount & episode-boundary masking
        device = z_all.device
        gammas = torch.pow(
            torch.tensor(self.cfg.gamma_horizon, device=device, dtype=torch.float32),
            torch.arange(horizon, device=device, dtype=torch.float32),
        ).unsqueeze(0)  # (1, K)

        if valid_step_mask is not None:
            step_w = gammas * valid_step_mask.float()
        else:
            step_w = gammas.expand(bsz, horizon)
        step_w_norm = step_w / step_w.sum().clamp_min(1e-8)  # (B, K)

        # 4. Multi-step JEPA latent prediction loss (global + node-level)
        # Global z_targets is trained end-to-end (no stop-grad), regularized by SIGReg.
        # Node-level h_targets is detached so unregularized node MSE cannot collapse H_t.
        z_mse = (z_preds.float() - z_targets.float()).square().mean(dim=-1)  # (B, K)
        loss_pred_z = (z_mse * step_w_norm).sum()

        h_mse = (h_preds.float() - h_targets.detach().float()).square().mean(dim=(-2, -1))  # (B, K)
        loss_pred_h = (h_mse * step_w_norm).sum()
        loss_pred = loss_pred_z + self.cfg.beta_node_pred * loss_pred_h

        # 5. SIGReg anti-collapse loss over all encoded states in batch: (B*(K+1), ld)
        loss_sigreg = self.sigreg(z_all)

        # 6. Physical auxiliary heads on predicted latents
        aux = self.predict_aux(z_preds)
        loss_reward = (
            F.smooth_l1_loss(aux["reward"].float(), reward_seq.float(), reduction="none")
            * step_w_norm
        ).sum()

        pos_w = torch.tensor(self.cfg.done_pos_weight, device=device, dtype=torch.float32)
        loss_done = (
            F.binary_cross_entropy_with_logits(
                aux["done_logit"].float(),
                done_seq.float(),
                pos_weight=pos_w,
                reduction="none",
            )
            * step_w_norm
        ).sum()

        loss_rho = (
            F.smooth_l1_loss(
                aux["max_rho"].float(),
                max_rho_seq.float(),
                beta=self.cfg.rho_huber_beta,
                reduction="none",
            )
            * step_w_norm
        ).sum()
        # Anchor risk head on current encoded state z_0 as well so encoder retains crisp rho precision
        if init_max_rho is not None:
            aux_0 = self.predict_aux(z_0)
            loss_rho_0 = F.smooth_l1_loss(
                aux_0["max_rho"].float(),
                init_max_rho.float(),
                beta=self.cfg.rho_huber_beta,
            )
            loss_rho = loss_rho + 0.5 * loss_rho_0

        loss_ovf = (
            F.mse_loss(aux["overload_frac"].float(), overload_frac_seq.float(), reduction="none")
            * step_w_norm
        ).sum()
        loss_risk = loss_rho + loss_ovf

        total_loss = (
            loss_pred
            + self.cfg.lambda_sigreg * loss_sigreg
            + self.cfg.lambda_reward * loss_reward
            + self.cfg.lambda_done * loss_done
            + self.cfg.lambda_risk * loss_risk
        )

        metrics = {
            "loss/total": float(total_loss.detach().item()),
            "loss/pred_z": float(loss_pred_z.detach().item()),
            "loss/pred_h": float(loss_pred_h.detach().item()),
            "loss/sigreg": float(loss_sigreg.detach().item()),
            "loss/reward": float(loss_reward.detach().item()),
            "loss/done": float(loss_done.detach().item()),
            "loss/risk": float(loss_risk.detach().item()),
            "pred/max_rho_mae": float(
                ((aux["max_rho"].detach().float() - max_rho_seq.float()).abs() * step_w_norm)
                .sum()
                .item()
            ),
        }
        metrics.update(latent_health_metrics(z_all.detach()))
        return total_loss, metrics
