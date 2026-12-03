"""Action-conditioned latent predictor for multi-step Graph-JEPA rollouts."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn


@dataclass(frozen=True)
class PredictorConfig:
    """Configuration for :class:`LatentGraphPredictor`."""

    d_model: int = 128
    latent_dim: int = 128
    action_node_dim: int = 4
    num_actions: int | None = None
    use_action_id_embed: bool = True
    n_heads: int = 4
    n_layers: int = 2
    mlp_ratio: float = 2.0
    dropout: float = 0.0


class AdaLNBlock(nn.Module):
    """Transformer block modulated by global action/state conditioning via AdaLN-Zero."""

    def __init__(
        self,
        d_model: int,
        cond_dim: int,
        n_heads: int = 4,
        mlp_ratio: float = 2.0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model, elementwise_affine=False)
        self.attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm2 = nn.LayerNorm(d_model, elementwise_affine=False)
        hidden = int(d_model * mlp_ratio)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, d_model),
            nn.Dropout(dropout),
        )
        # Predict (shift1, scale1, gate1, shift2, scale2, gate2)
        self.ada_ln = nn.Sequential(
            nn.SiLU(),
            nn.Linear(cond_dim, 6 * d_model),
        )
        # Zero-init final projection for identity-start residual stability
        nn.init.zeros_(self.ada_ln[-1].weight)
        nn.init.zeros_(self.ada_ln[-1].bias)

    def forward(
        self,
        x: torch.Tensor,
        cond: torch.Tensor,
        node_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        shift1, scale1, gate1, shift2, scale2, gate2 = self.ada_ln(cond).chunk(6, dim=-1)

        h = self.norm1(x) * (1.0 + scale1.unsqueeze(1)) + shift1.unsqueeze(1)
        key_padding_mask = (~node_mask) if node_mask is not None else None
        attn_out, _ = self.attn(h, h, h, key_padding_mask=key_padding_mask, need_weights=False)
        x = x + gate1.unsqueeze(1) * attn_out

        h2 = self.norm2(x) * (1.0 + scale2.unsqueeze(1)) + shift2.unsqueeze(1)
        x = x + gate2.unsqueeze(1) * self.ffn(h2)

        if node_mask is not None:
            x = x * node_mask.to(x.dtype).unsqueeze(-1)
        return x


class LatentGraphPredictor(nn.Module):
    """Predicts next-step node and global latents ``(H_{t+1}, z_{t+1})`` given action ``a_t``.

    Actions are injected at two levels:
    - **Local graph delta** ``action_node_features`` of shape ``(B, N, 4)`` added
      directly to the impacted substation busbars.
    - **Global conditioning** combining pooled action delta, current global latent
      ``z_t``, and an optional discrete action embedding.
    """

    def __init__(self, cfg: PredictorConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or PredictorConfig()
        d = self.cfg.d_model
        ld = self.cfg.latent_dim

        self.act_node_proj = nn.Linear(self.cfg.action_node_dim, d)
        self.z_to_cond = nn.Linear(ld, d)
        self.act_pool_to_cond = nn.Linear(d, d)

        if self.cfg.use_action_id_embed and self.cfg.num_actions is not None:
            self.act_id_embed: nn.Embedding | None = nn.Embedding(self.cfg.num_actions, d)
        else:
            self.act_id_embed = None

        self.cond_fuse = nn.Sequential(
            nn.Linear(d, d),
            nn.SiLU(),
            nn.Linear(d, d),
        )

        self.blocks = nn.ModuleList(
            [
                AdaLNBlock(
                    d_model=d,
                    cond_dim=d,
                    n_heads=self.cfg.n_heads,
                    mlp_ratio=self.cfg.mlp_ratio,
                    dropout=self.cfg.dropout,
                )
                for _ in range(self.cfg.n_layers)
            ]
        )

        self.node_delta = nn.Sequential(
            nn.LayerNorm(d),
            nn.Linear(d, d),
        )
        self.global_delta = nn.Sequential(
            nn.LayerNorm(d + d),
            nn.Linear(d + d, d),
            nn.GELU(),
            nn.Linear(d, ld),
        )

    def step(
        self,
        node_latents: torch.Tensor,
        global_latent: torch.Tensor,
        action_node_features: torch.Tensor,
        action_ids: torch.Tensor | None = None,
        node_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Advance latent state by one step."""
        act_local = self.act_node_proj(action_node_features)  # (B, N, d)
        if node_mask is not None:
            act_local = act_local * node_mask.to(act_local.dtype).unsqueeze(-1)

        # Global conditioning vector
        act_pooled = act_local.sum(dim=1)  # Sum preserves exact impact magnitude regardless of N
        cond = self.z_to_cond(global_latent) + self.act_pool_to_cond(act_pooled)
        if self.act_id_embed is not None and action_ids is not None:
            cond = cond + self.act_id_embed(action_ids)
        cond = self.cond_fuse(cond)

        x = node_latents + act_local
        for block in self.blocks:
            x = block(x, cond, node_mask=node_mask)

        # Residual update in latent space for stable multi-step rollouts
        next_node_latents = node_latents + self.node_delta(x)
        if node_mask is not None:
            mask_f = node_mask.to(next_node_latents.dtype).unsqueeze(-1)
            next_node_latents = next_node_latents * mask_f
            x_pool = (x * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp_min(1.0)
        else:
            x_pool = x.mean(dim=1)

        next_global_latent = global_latent + self.global_delta(torch.cat([x_pool, cond], dim=-1))
        return next_node_latents, next_global_latent

    def rollout(
        self,
        node_latents: torch.Tensor,
        global_latent: torch.Tensor,
        action_node_seq: torch.Tensor,
        action_id_seq: torch.Tensor | None = None,
        node_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Autoregressively unroll latent dynamics for ``K`` steps.

        Args:
            node_latents: Initial ``H_t`` of shape ``(B, N, d)``.
            global_latent: Initial ``z_t`` of shape ``(B, ld)``.
            action_node_seq: Action graph deltas ``(B, K, N, action_node_dim)``.
            action_id_seq: Optional discrete action IDs ``(B, K)``.
            node_mask: Optional node validity mask ``(B, N)``.

        Returns:
            ``(pred_node_seq, pred_global_seq)`` with shapes ``(B, K, N, d)`` and ``(B, K, ld)``.
        """
        horizon = action_node_seq.shape[1]
        h_curr = node_latents
        z_curr = global_latent

        h_preds: list[torch.Tensor] = []
        z_preds: list[torch.Tensor] = []
        for k in range(horizon):
            a_ids_k = action_id_seq[:, k] if action_id_seq is not None else None
            h_curr, z_curr = self.step(
                h_curr,
                z_curr,
                action_node_seq[:, k],
                action_ids=a_ids_k,
                node_mask=node_mask,
            )
            h_preds.append(h_curr)
            z_preds.append(z_curr)

        return torch.stack(h_preds, dim=1), torch.stack(z_preds, dim=1)
