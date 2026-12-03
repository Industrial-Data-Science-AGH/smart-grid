"""Joint Counterfactual Causal Graph-JEPA + Policy Distillation trainer.

Eliminates offline action confounding by fine-tuning Graph-JEPA jointly on:
1. Multi-step real trajectory sequences (preserves K-step horizon & SIGReg N(0, I)),
2. Counterfactual action branches from identical stressed states (teaches exact
   causal effect of every substation split / line switch on max_rho, blackout,
   and next-state latent representations),
3. Listwise causal utility distillation into ``policy_head`` & ``value_head``
   (enables both <2 ms pure policy inference and sharp multi-step Latent MPC).

Usage:
    python -m core.training.train_counterfactual --init-ckpt checkpoint/graph_jepa_bus14_d0_wm.pt
"""

from __future__ import annotations

import argparse
import dataclasses
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

from core.agents.graph_jepa import (
    GraphEncoderConfig,
    GraphJEPAConfig,
    GraphJEPAWorldModel,
    latent_health_metrics,
    load_world_model_checkpoint,
)
from core.training.counterfactual import (
    CounterfactualCollectConfig,
    CounterfactualDataset,
    collect_counterfactual_dataset,
)
from core.training.replay_buffer import GraphSequenceReplayBuffer
from core.training.train_world_model import load_or_collect_datasets


def _causal_utility(
    max_rho: torch.Tensor,
    overload_frac: torch.Tensor,
    done_prob: torch.Tensor,
    done_penalty: float = 4.0,
    rho_weight: float = 4.0,
    ovf_weight: float = 1.0,
) -> torch.Tensor:
    """Higher-is-better physical safety utility for ranking counterfactual actions."""
    return -rho_weight * max_rho - ovf_weight * overload_frac - done_penalty * done_prob


def compute_counterfactual_loss(
    model: GraphJEPAWorldModel,
    cf_batch: dict[str, torch.Tensor],
    ranking_temp: float = 6.0,
    policy_temp: float = 8.0,
    w_cf_rho: float = 8.0,
    w_cf_done: float = 2.0,
    w_cf_rank: float = 2.0,
    w_cf_latent: float = 1.0,
    w_policy: float = 2.0,
    w_value: float = 0.5,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute causal counterfactual prediction, latent transition, and policy distillation losses."""
    anchor_nodes = cf_batch["anchor_nodes"]            # (B, N, Dn)
    anchor_edges = cf_batch["anchor_edges"]            # (B, N, N, De)
    anchor_emasks = cf_batch["anchor_edge_masks"]      # (B, N, N)
    anchor_max_rho = cf_batch["anchor_max_rho"]        # (B,)
    sim_max_rho = cf_batch["sim_max_rho"]              # (B, A)
    sim_ovf = cf_batch["sim_overload_frac"]            # (B, A)
    sim_rew = cf_batch["sim_reward"]                   # (B, A)
    sim_done = cf_batch["sim_done"]                    # (B, A) float
    act_table = cf_batch["action_node_table"]          # (A, N, 4)

    bsz, n_nodes, _ = anchor_nodes.shape
    num_actions = act_table.shape[0]
    device = anchor_nodes.device

    # 1. Encode all anchor states once
    h_0, z_0, _ = model.encode(anchor_nodes, anchor_edges, anchor_emasks)  # (B, N, d), (B, ld)

    # Anchor risk head on current state z_0 as well
    aux_0 = model.predict_aux(z_0)
    loss_rho_0 = F.smooth_l1_loss(aux_0["max_rho"].float(), anchor_max_rho.float(), beta=0.03)

    # 2. Predict ALL A counterfactual actions in one batched GPU call: (B * A, ...)
    h_exp = h_0.unsqueeze(1).expand(bsz, num_actions, n_nodes, -1).reshape(bsz * num_actions, n_nodes, -1)
    z_exp = z_0.unsqueeze(1).expand(bsz, num_actions, -1).reshape(bsz * num_actions, -1)
    act_nodes_exp = act_table.unsqueeze(0).expand(bsz, num_actions, n_nodes, -1).reshape(bsz * num_actions, n_nodes, -1)
    act_ids_exp = torch.arange(num_actions, device=device, dtype=torch.long).unsqueeze(0).expand(bsz, num_actions).reshape(-1)

    h_cf_pred, z_cf_pred = model.predictor.step(h_exp, z_exp, act_nodes_exp, action_ids=act_ids_exp)
    h_cf_pred = h_cf_pred.reshape(bsz, num_actions, n_nodes, -1)
    z_cf_pred = z_cf_pred.reshape(bsz, num_actions, -1)

    aux_cf = model.predict_aux(z_cf_pred)  # each (B, A)
    pred_rho = aux_cf["max_rho"].float()
    pred_ovf = aux_cf["overload_frac"].float()
    pred_done_logit = aux_cf["done_logit"].float()
    pred_done_prob = torch.sigmoid(pred_done_logit)
    pred_rew = aux_cf["reward"].float()

    # 3. Exact causal outcome losses (mask out diverged actions from rho regression!)
    safe_mask = (1.0 - sim_done).clamp(0.0, 1.0)
    safe_denom = safe_mask.sum().clamp_min(1.0)
    loss_cf_rho = (
        F.smooth_l1_loss(pred_rho, sim_max_rho.float(), beta=0.03, reduction="none") * safe_mask
    ).sum() / safe_denom + 0.5 * loss_rho_0

    loss_cf_ovf = (
        F.mse_loss(pred_ovf, sim_ovf.float(), reduction="none") * safe_mask
    ).sum() / safe_denom

    loss_cf_rew = F.smooth_l1_loss(pred_rew, sim_rew.float(), beta=0.5)

    # Balanced BCE across safe vs blackout actions
    pos_rate = sim_done.mean().clamp(0.02, 0.5)
    pos_weight = ((1.0 - pos_rate) / pos_rate).clamp(1.0, 10.0)
    loss_cf_done = F.binary_cross_entropy_with_logits(pred_done_logit, sim_done, pos_weight=pos_weight)

    # 4. Listwise causal ranking KL loss (forces predictor to rank life-saving bus splits #1!)
    true_util = _causal_utility(sim_max_rho.float(), sim_ovf.float(), sim_done.float())
    pred_util = _causal_utility(pred_rho, pred_ovf, pred_done_prob)

    target_dist = F.softmax(true_util * ranking_temp, dim=-1)
    pred_log_dist = F.log_softmax(pred_util * ranking_temp, dim=-1)
    loss_cf_rank = F.kl_div(pred_log_dist, target_dist, reduction="batchmean")

    # 5. Counterfactual JEPA latent transition alignment on stored valid next-state branches
    b_act_ids = cf_batch["branch_action_ids"]       # (B, B_next)
    b_next_nodes = cf_batch["branch_next_nodes"]    # (B, B_next, N, Dn)
    b_next_edges = cf_batch["branch_next_edges"]    # (B, B_next, N, N, De)
    b_next_emasks = cf_batch["branch_next_emasks"]  # (B, B_next, N, N)
    b_valid = cf_batch["branch_valid"].float()      # (B, B_next)
    b_next = b_act_ids.shape[1]

    h_next_true, z_next_true, _ = model.encode(
        b_next_nodes.reshape(bsz * b_next, n_nodes, -1),
        b_next_edges.reshape(bsz * b_next, n_nodes, n_nodes, -1),
        b_next_emasks.reshape(bsz * b_next, n_nodes, n_nodes),
    )
    h_next_true = h_next_true.reshape(bsz, b_next, n_nodes, -1)
    z_next_true = z_next_true.reshape(bsz, b_next, -1)

    # Gather predicted latents corresponding to the stored branch action IDs
    batch_idx = torch.arange(bsz, device=device).unsqueeze(1).expand(bsz, b_next)
    z_branch_pred = z_cf_pred[batch_idx, b_act_ids]  # (B, B_next, ld)
    h_branch_pred = h_cf_pred[batch_idx, b_act_ids]  # (B, B_next, N, d)

    v_denom = b_valid.sum().clamp_min(1.0)
    loss_cf_z = ((z_branch_pred.float() - z_next_true.float()).square().mean(dim=-1) * b_valid).sum() / v_denom
    loss_cf_h = (
        (h_branch_pred.float() - h_next_true.detach().float()).square().mean(dim=(-2, -1)) * b_valid
    ).sum() / v_denom
    loss_cf_latent = loss_cf_z + model.cfg.beta_node_pred * loss_cf_h

    # Include counterfactual anchor & next-state latents in SIGReg to keep manifold N(0, I)
    z_pool_sig = torch.cat([z_0, z_next_true.reshape(-1, z_0.shape[-1])], dim=0)
    loss_cf_sigreg = model.sigreg(z_pool_sig)

    # 6. Policy & Value distillation directly on z_0
    pol_logits, _ = model.policy_and_value(z_0)
    pol_target = F.softmax(true_util * policy_temp, dim=-1)
    loss_policy = F.kl_div(F.log_softmax(pol_logits.float(), dim=-1), pol_target, reduction="batchmean")

    best_util = true_util.max(dim=-1).values
    v1 = model.value_head_1(z_0).squeeze(-1).float()
    v2 = model.value_head_2(z_0).squeeze(-1).float()
    loss_value = 0.5 * (F.mse_loss(v1, best_util) + F.mse_loss(v2, best_util))

    total = (
        w_cf_rho * (loss_cf_rho + loss_cf_ovf)
        + 0.25 * loss_cf_rew
        + w_cf_done * loss_cf_done
        + w_cf_rank * loss_cf_rank
        + w_cf_latent * loss_cf_latent
        + model.cfg.lambda_sigreg * loss_cf_sigreg
        + w_policy * loss_policy
        + w_value * loss_value
    )

    metrics = {
        "cf/total": float(total.detach().item()),
        "cf/rho_loss": float(loss_cf_rho.detach().item()),
        "cf/done_loss": float(loss_cf_done.detach().item()),
        "cf/rank_kl": float(loss_cf_rank.detach().item()),
        "cf/latent_z": float(loss_cf_z.detach().item()),
        "cf/policy_kl": float(loss_policy.detach().item()),
        "cf/sigreg": float(loss_cf_sigreg.detach().item()),
    }
    return total, metrics


@torch.no_grad()
def evaluate_counterfactual(
    model: GraphJEPAWorldModel,
    val_cf: CounterfactualDataset,
    action_node_table: np.ndarray,
    device: torch.device,
    batch_size: int = 32,
    use_bf16: bool = True,
) -> dict[str, float]:
    """Evaluate causal action-ranking accuracy on unseen validation chronics."""
    was_training = model.training
    model.eval()

    n_total = len(val_cf)
    rho_abs_errs: list[np.ndarray] = []
    done_probs_all: list[np.ndarray] = []
    done_trues_all: list[np.ndarray] = []

    mpc_rho_gaps: list[float] = []
    mpc_safe_hits: list[float] = []
    mpc_top5_rho_gaps: list[float] = []
    pol_rho_gaps: list[float] = []
    pol_safe_hits: list[float] = []
    z_list: list[torch.Tensor] = []

    for start in range(0, n_total, batch_size):
        end = min(start + batch_size, n_total)
        idx = np.arange(start, end, dtype=np.int64)
        batch = val_cf.sample_batch(
            batch_size=len(idx),
            action_node_table=action_node_table,
            device=device,
            indices=idx,
        )
        bsz, n_nodes, _ = batch["anchor_nodes"].shape
        num_actions = action_node_table.shape[0]
        act_table_t = batch["action_node_table"]

        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            h_0, z_0, _ = model.encode(
                batch["anchor_nodes"], batch["anchor_edges"], batch["anchor_edge_masks"]
            )
            pol_logits, _ = model.policy_and_value(z_0)

            h_exp = h_0.unsqueeze(1).expand(bsz, num_actions, n_nodes, -1).reshape(bsz * num_actions, n_nodes, -1)
            z_exp = z_0.unsqueeze(1).expand(bsz, num_actions, -1).reshape(bsz * num_actions, -1)
            act_nodes_exp = act_table_t.unsqueeze(0).expand(bsz, num_actions, n_nodes, -1).reshape(bsz * num_actions, n_nodes, -1)
            act_ids_exp = torch.arange(num_actions, device=device, dtype=torch.long).unsqueeze(0).expand(bsz, num_actions).reshape(-1)
            _, z_cf = model.predictor.step(h_exp, z_exp, act_nodes_exp, action_ids=act_ids_exp)
            z_cf = z_cf.reshape(bsz, num_actions, -1)
            aux = model.predict_aux(z_cf)

        z_list.append(z_0.float().cpu())
        pred_rho = aux["max_rho"].float().cpu().numpy()
        pred_ovf = aux["overload_frac"].float().cpu().numpy()
        pred_done = torch.sigmoid(aux["done_logit"].float()).cpu().numpy()
        pol_np = pol_logits.float().cpu().numpy()

        true_rho = batch["sim_max_rho"].cpu().numpy()
        true_done = batch["sim_done"].cpu().numpy() > 0.5

        safe_mask = ~true_done
        if np.any(safe_mask):
            rho_abs_errs.append(np.abs(pred_rho[safe_mask] - true_rho[safe_mask]))
        done_probs_all.append(pred_done.reshape(-1))
        done_trues_all.append(true_done.astype(np.float32).reshape(-1))

        # Causal ranking score
        pred_score = -4.0 * pred_rho - 1.0 * pred_ovf - 4.0 * pred_done

        for b in range(bsz):
            if np.all(true_done[b]):
                continue
            oracle_best_rho = float(true_rho[b, ~true_done[b]].min())

            # Pure predictor top-1 & top-5 (for Shield)
            order = np.argsort(pred_score[b])[::-1]
            a_mpc = int(order[0])
            mpc_safe = not bool(true_done[b, a_mpc])
            mpc_safe_hits.append(float(mpc_safe))
            mpc_rho_gaps.append((float(true_rho[b, a_mpc]) if mpc_safe else 2.0) - oracle_best_rho)

            top5 = order[:5]
            top5_safe = [float(true_rho[b, a]) for a in top5 if not true_done[b, a]]
            best_top5_rho = min(top5_safe) if top5_safe else 2.0
            mpc_top5_rho_gaps.append(best_top5_rho - oracle_best_rho)

            # Fast policy_head top-1
            a_pol = int(np.argmax(pol_np[b]))
            pol_safe = not bool(true_done[b, a_pol])
            pol_safe_hits.append(float(pol_safe))
            pol_rho_gaps.append((float(true_rho[b, a_pol]) if pol_safe else 2.0) - oracle_best_rho)

    z_all = torch.cat(z_list, dim=0)
    health = latent_health_metrics(z_all)
    y_true = np.concatenate(done_trues_all)
    y_prob = np.concatenate(done_probs_all)
    done_auc = float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) >= 2 else float("nan")

    metrics = {
        "val_cf/rho_mae": float(np.concatenate(rho_abs_errs).mean()),
        "val_cf/done_auroc": done_auc,
        "val_cf/mpc_top1_rho_gap": float(np.mean(mpc_rho_gaps)),
        "val_cf/mpc_top1_safe_pct": 100.0 * float(np.mean(mpc_safe_hits)),
        "val_cf/mpc_top5_rho_gap": float(np.mean(mpc_top5_rho_gaps)),
        "val_cf/pol_top1_rho_gap": float(np.mean(pol_rho_gaps)),
        "val_cf/pol_top1_safe_pct": 100.0 * float(np.mean(pol_safe_hits)),
        "val_cf/std": health["latent/std_mean"],
        "val_cf/erank": health["latent/effective_rank"],
    }
    if was_training:
        model.train()
    return metrics


def _cosine_lr(step: int, total_steps: int, warmup_steps: int, base_lr: float, min_lr: float) -> float:
    if step < warmup_steps:
        return base_lr * float(step + 1) / float(max(warmup_steps, 1))
    progress = float(step - warmup_steps) / float(max(total_steps - warmup_steps, 1))
    return min_lr + (base_lr - min_lr) * 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))


def load_or_collect_cf(
    env_id: str,
    difficulty: int,
    train_anchors: int,
    val_anchors: int,
    n_workers: int,
    cache_dir: Path,
    seed: int,
    force_recollect: bool = False,
) -> tuple[CounterfactualDataset, CounterfactualDataset, np.ndarray]:
    ds_dir = cache_dir / f"cf_{env_id}_d{difficulty}_tr{train_anchors}_va{val_anchors}_s{seed}"
    tr_path = ds_dir / "train_cf.npz"
    va_path = ds_dir / "val_cf.npz"
    act_path = ds_dir / "action_table.npy"

    if (not force_recollect) and tr_path.exists() and va_path.exists() and act_path.exists():
        print(f"[cf-data] Loading cached counterfactual datasets from {ds_dir}")
        return CounterfactualDataset.load(tr_path), CounterfactualDataset.load(va_path), np.load(act_path)

    t0 = time.perf_counter()
    print(
        f"[cf-data] Collecting {train_anchors:,} train (chronics 30..1003) + "
        f"{val_anchors:,} val (chronics 15..29) counterfactual anchors on {env_id} with {n_workers} workers..."
    )
    train_cf, act_table = collect_counterfactual_dataset(
        CounterfactualCollectConfig(
            env_id=env_id,
            difficulty=difficulty,
            num_anchors=train_anchors,
            n_workers=n_workers,
            chronic_start=30,
            chronic_end=1004,
            seed=seed,
        )
    )
    val_cf, _ = collect_counterfactual_dataset(
        CounterfactualCollectConfig(
            env_id=env_id,
            difficulty=difficulty,
            num_anchors=val_anchors,
            n_workers=max(1, min(n_workers, 4)),
            chronic_start=15,
            chronic_end=30,
            seed=seed + 10_000,
        )
    )
    ds_dir.mkdir(parents=True, exist_ok=True)
    train_cf.save(tr_path)
    val_cf.save(va_path)
    np.save(act_path, act_table)
    dt = time.perf_counter() - t0
    print(f"[cf-data] Collected & cached in {dt:.1f}s")
    print(f"  train_cf stats: {train_cf.stats()}")
    print(f"  val_cf   stats: {val_cf.stats()}")
    return train_cf, val_cf, act_table


def train_counterfactual(args: argparse.Namespace) -> dict[str, Any]:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device("cuda" if (torch.cuda.is_available() and not args.cpu) else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported() and (not args.no_bf16)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    train_cf, val_cf, act_table = load_or_collect_cf(
        env_id=args.env_id,
        difficulty=args.difficulty,
        train_anchors=args.train_anchors,
        val_anchors=args.val_anchors,
        n_workers=args.n_workers,
        cache_dir=Path(args.cache_dir),
        seed=args.seed,
        force_recollect=args.force_recollect,
    )

    # Also load multi-step trajectory buffer to preserve K=5 rollout stability & SIGReg
    seq_buf: GraphSequenceReplayBuffer | None = None
    if args.seq_weight > 0.0:
        seq_buf, _, _ = load_or_collect_datasets(
            env_id=args.env_id,
            difficulty=args.difficulty,
            train_steps=args.seq_train_steps,
            val_steps=args.seq_val_steps,
            n_workers=args.n_workers,
            cache_dir=Path(args.cache_dir),
            seed=42,
            force_recollect=False,
        )

    init_ckpt = Path(args.init_ckpt) if args.init_ckpt else None
    if init_ckpt is not None and init_ckpt.exists():
        print(f"[model] Loading pretrained Graph-JEPA from {init_ckpt}")
        model, _, _ = load_world_model_checkpoint(str(init_ckpt), device=device)
        cfg = model.cfg
    else:
        cfg = GraphJEPAConfig(
            encoder=GraphEncoderConfig(d_model=128, latent_dim=64, n_heads=4, n_layers=3),
            num_actions=int(act_table.shape[0]),
            lambda_sigreg=0.025,
            lambda_risk=5.0,
        )
        model = GraphJEPAWorldModel(cfg).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    rng = np.random.default_rng(args.seed + 17)
    save_path = Path(args.save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    init_val = evaluate_counterfactual(model, val_cf, act_table, device, use_bf16=use_bf16)
    print(
        f"[step     0] cf_rho_mae={init_val['val_cf/rho_mae']:.4f} "
        f"mpc_gap@1={init_val['val_cf/mpc_top1_rho_gap']:.4f} (safe={init_val['val_cf/mpc_top1_safe_pct']:.1f}%) "
        f"mpc_gap@5={init_val['val_cf/mpc_top5_rho_gap']:.4f} | "
        f"pol_gap@1={init_val['val_cf/pol_top1_rho_gap']:.4f} (safe={init_val['val_cf/pol_top1_safe_pct']:.1f}%) | "
        f"done_auc={init_val['val_cf/done_auroc']:.3f} std={init_val['val_cf/std']:.2f} erank={init_val['val_cf/erank']:.1f}"
    )

    best_score = float("inf")
    final_val = init_val
    t0 = time.perf_counter()

    model.train()
    for step in range(1, args.updates + 1):
        lr = _cosine_lr(step - 1, args.updates, args.warmup_steps, args.lr, args.min_lr)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        cf_batch = train_cf.sample_batch(
            batch_size=args.cf_batch_size,
            action_node_table=act_table,
            device=device,
            rng=rng,
        )

        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            cf_loss, cf_met = compute_counterfactual_loss(model, cf_batch)
            total_loss = cf_loss
            if seq_buf is not None and args.seq_weight > 0.0:
                seq_batch = seq_buf.sample_sequences(
                    batch_size=args.seq_batch_size,
                    horizon=args.horizon,
                    action_node_table=act_table,
                    device=device,
                    risky_frac=0.30,
                    rng=rng,
                )
                seq_loss, _ = model.compute_world_model_loss(**seq_batch)
                total_loss = total_loss + args.seq_weight * seq_loss

        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()

        if step % args.eval_every == 0 or step == args.updates:
            elapsed = time.perf_counter() - t0
            val = evaluate_counterfactual(model, val_cf, act_table, device, use_bf16=use_bf16)
            final_val = val
            sps = step / max(elapsed, 1e-6)
            print(
                f"[step {step:4d}/{args.updates} | {elapsed:5.1f}s | {sps:4.1f} upd/s] "
                f"cf_rho={val['val_cf/rho_mae']:.4f} "
                f"mpc_gap@1={val['val_cf/mpc_top1_rho_gap']:.4f} (safe={val['val_cf/mpc_top1_safe_pct']:.1f}%) "
                f"mpc_gap@5={val['val_cf/mpc_top5_rho_gap']:.4f} | "
                f"pol_gap@1={val['val_cf/pol_top1_rho_gap']:.4f} (safe={val['val_cf/pol_top1_safe_pct']:.1f}%) | "
                f"auc={val['val_cf/done_auroc']:.3f} std={val['val_cf/std']:.2f} erank={val['val_cf/erank']:.1f}"
            )

            # Track best model by combined top-1 causal rho gap + top-5 shield gap
            score = val["val_cf/mpc_top1_rho_gap"] + val["val_cf/pol_top1_rho_gap"]
            if score < best_score:
                best_score = score
                torch.save(
                    {
                        "model_state_dict": model.state_dict(),
                        "config": dataclasses.asdict(cfg),
                        "env_id": args.env_id,
                        "difficulty": args.difficulty,
                        "action_node_table": act_table,
                        "step": step,
                        "val_metrics": val,
                    },
                    save_path,
                )

    print(f"[done] Saved best causal Graph-JEPA checkpoint to {save_path}")
    return {"best_score": best_score, "final_val": final_val, "checkpoint": str(save_path)}


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train Counterfactual Causal Graph-JEPA + Policy")
    p.add_argument("--env-id", type=str, default="bus14")
    p.add_argument("--difficulty", type=int, default=0)
    p.add_argument("--init-ckpt", type=str, default="checkpoint/graph_jepa_bus14_d0_wm.pt")
    p.add_argument("--save-path", type=str, default="checkpoint/graph_jepa_bus14_d0_causal.pt")
    p.add_argument("--cache-dir", type=str, default="checkpoint/datasets")

    # Counterfactual collection
    p.add_argument("--train-anchors", type=int, default=2400)
    p.add_argument("--val-anchors", type=int, default=300)
    p.add_argument("--n-workers", type=int, default=10)
    p.add_argument("--force-recollect", action="store_true")

    # Joint multi-step trajectory regularization
    p.add_argument("--seq-train-steps", type=int, default=30_000)
    p.add_argument("--seq-val-steps", type=int, default=5_000)
    p.add_argument("--seq-weight", type=float, default=0.5)
    p.add_argument("--seq-batch-size", type=int, default=64)
    p.add_argument("--horizon", type=int, default=5)

    # Optimization
    p.add_argument("--cf-batch-size", type=int, default=16)
    p.add_argument("--updates", type=int, default=1500)
    p.add_argument("--eval-every", type=int, default=250)
    p.add_argument("--warmup-steps", type=int, default=80)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--min-lr", type=float, default=3e-5)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=100)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--no-bf16", action="store_true")
    return p


if __name__ == "__main__":
    train_counterfactual(build_arg_parser().parse_args())
