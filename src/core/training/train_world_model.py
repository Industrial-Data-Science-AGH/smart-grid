"""Offline pretraining and multi-step physical diagnostics for Graph-JEPA World Model.

Usage inside the GPU dev container:
    python -m core.training.train_world_model --env-id bus14 --train-steps 25000 --val-steps 4000 --updates 1500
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
from sklearn.metrics import average_precision_score, roc_auc_score

from core.agents.graph_jepa import (
    GraphEncoderConfig,
    GraphJEPAConfig,
    GraphJEPAWorldModel,
    latent_health_metrics,
)
from core.training.collector import CollectionConfig, collect_replay_buffer
from core.training.replay_buffer import GraphSequenceReplayBuffer


@torch.no_grad()
def evaluate_world_model(
    model: GraphJEPAWorldModel,
    val_buf: GraphSequenceReplayBuffer,
    action_node_table: np.ndarray,
    horizon: int,
    device: torch.device,
    batch_size: int = 128,
    n_batches: int = 16,
    use_bf16: bool = True,
    seed: int = 999,
) -> dict[str, float]:
    """Evaluate multi-step latent prediction, SIGReg health, thermal rho MAE, and blackout detection."""
    was_training = model.training
    model.eval()
    rng = np.random.default_rng(seed)

    # Accumulators across evaluation batches
    rho_abs_err_k = np.zeros(horizon, dtype=np.float64)
    persist_abs_err_k = np.zeros(horizon, dtype=np.float64)
    valid_cnt_k = np.zeros(horizon, dtype=np.float64)
    rew_abs_err = 0.0
    rew_cnt = 0.0

    pred_z_mses: list[float] = []
    sigregs: list[float] = []
    z_all_list: list[torch.Tensor] = []
    done_probs_all: list[np.ndarray] = []
    done_targets_all: list[np.ndarray] = []

    for _ in range(n_batches):
        batch = val_buf.sample_sequences(
            batch_size=batch_size,
            horizon=horizon,
            action_node_table=action_node_table,
            device=device,
            risky_frac=0.35,  # Ensure enough rare blackouts in val batches for AUROC/PR-AUC
            rng=rng,
        )
        init_max_rho = batch.pop("init_max_rho")

        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            bsz, seq_len, n_nodes, _ = batch["node_seq"].shape
            h_all, z_all, _ = model.encode(
                batch["node_seq"].reshape(bsz * seq_len, n_nodes, -1),
                batch["edge_seq"].reshape(bsz * seq_len, n_nodes, n_nodes, -1),
                batch["edge_mask_seq"].reshape(bsz * seq_len, n_nodes, n_nodes),
            )
            h_all = h_all.reshape(bsz, seq_len, n_nodes, -1)
            z_all = z_all.reshape(bsz, seq_len, -1)

            _, z_preds = model.predictor.rollout(
                h_all[:, 0],
                z_all[:, 0],
                batch["action_node_seq"],
                action_id_seq=batch["action_id_seq"],
            )
            aux = model.predict_aux(z_preds)
            sig = model.sigreg(z_all)

        valid = batch["valid_step_mask"].float()  # (B, K)
        z_mse = ((z_preds.float() - z_all[:, 1:].float()).square().mean(dim=-1) * valid).sum() / valid.sum().clamp_min(1.0)
        pred_z_mses.append(float(z_mse.item()))
        sigregs.append(float(sig.item()))
        z_all_list.append(z_all[:, 0].float().cpu())

        # Per-horizon max_rho MAE vs naive persistence baseline (rho_{t+k} = rho_t)
        pred_rho = aux["max_rho"].float().cpu().numpy()
        true_rho = batch["max_rho_seq"].float().cpu().numpy()
        init_rho = init_max_rho.float().cpu().numpy()[:, None]  # (B, 1)
        valid_np = valid.cpu().numpy()

        rho_abs_err_k += (np.abs(pred_rho - true_rho) * valid_np).sum(axis=0)
        persist_abs_err_k += (np.abs(init_rho - true_rho) * valid_np).sum(axis=0)
        valid_cnt_k += valid_np.sum(axis=0)

        # Reward MAE
        pred_rew = aux["reward"].float().cpu().numpy()
        true_rew = batch["reward_seq"].float().cpu().numpy()
        rew_abs_err += float((np.abs(pred_rew - true_rew) * valid_np).sum())
        rew_cnt += float(valid_np.sum())

        # Blackout (done) probabilities on valid steps
        valid_bool = valid_np > 0.5
        done_probs = torch.sigmoid(aux["done_logit"].float()).cpu().numpy()[valid_bool]
        done_true = batch["done_seq"].float().cpu().numpy()[valid_bool]
        done_probs_all.append(done_probs)
        done_targets_all.append(done_true)

    metrics: dict[str, float] = {
        "val/pred_z_mse": float(np.mean(pred_z_mses)),
        "val/sigreg": float(np.mean(sigregs)),
        "val/reward_mae": rew_abs_err / max(rew_cnt, 1.0),
    }

    for k in range(horizon):
        denom = max(valid_cnt_k[k], 1.0)
        metrics[f"val/rho_mae@k={k + 1}"] = float(rho_abs_err_k[k] / denom)
        metrics[f"val/persist_rho_mae@k={k + 1}"] = float(persist_abs_err_k[k] / denom)

    metrics["val/rho_mae_mean"] = float(rho_abs_err_k.sum() / max(valid_cnt_k.sum(), 1.0))
    metrics["val/persist_rho_mae_mean"] = float(persist_abs_err_k.sum() / max(valid_cnt_k.sum(), 1.0))

    y_prob = np.concatenate(done_probs_all)
    y_true = np.concatenate(done_targets_all)
    if len(np.unique(y_true)) >= 2:
        metrics["val/done_auroc"] = float(roc_auc_score(y_true, y_prob))
        metrics["val/done_ap"] = float(average_precision_score(y_true, y_prob))
    else:
        metrics["val/done_auroc"] = float("nan")
        metrics["val/done_ap"] = float("nan")
    metrics["val/done_pos_rate"] = float(y_true.mean())

    z_cat = torch.cat(z_all_list, dim=0)
    health = latent_health_metrics(z_cat)
    for k, v in health.items():
        metrics[f"val/{k}"] = v

    if was_training:
        model.train()
    return metrics


def _cosine_lr(step: int, total_steps: int, warmup_steps: int, base_lr: float, min_lr: float) -> float:
    if step < warmup_steps:
        return base_lr * float(step + 1) / float(max(warmup_steps, 1))
    progress = float(step - warmup_steps) / float(max(total_steps - warmup_steps, 1))
    cosine = 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))
    return min_lr + (base_lr - min_lr) * cosine


def load_or_collect_datasets(
    env_id: str,
    difficulty: int,
    train_steps: int,
    val_steps: int,
    n_workers: int,
    cache_dir: Path,
    seed: int,
    force_recollect: bool = False,
) -> tuple[GraphSequenceReplayBuffer, GraphSequenceReplayBuffer, np.ndarray]:
    """Load cached train/val replay buffers or collect them in parallel across CPU cores."""
    ds_dir = cache_dir / f"{env_id}_d{difficulty}_tr{train_steps}_va{val_steps}_s{seed}"
    train_path = ds_dir / "train_buf.npz"
    val_path = ds_dir / "val_buf.npz"
    act_path = ds_dir / "action_table.npy"

    if (not force_recollect) and train_path.exists() and val_path.exists() and act_path.exists():
        print(f"[dataset] Loading cached buffers from {ds_dir}")
        train_buf = GraphSequenceReplayBuffer.load(train_path)
        val_buf = GraphSequenceReplayBuffer.load(val_path)
        action_table = np.load(act_path)
        return train_buf, val_buf, action_table

    t0 = time.perf_counter()
    print(f"[dataset] Collecting {train_steps:,} train + {val_steps:,} val steps on {env_id} (d={difficulty}) with {n_workers} workers...")
    train_buf, action_table = collect_replay_buffer(
        CollectionConfig(
            env_id=env_id,
            difficulty=difficulty,
            total_steps=train_steps,
            n_workers=n_workers,
            seed=seed,
        )
    )
    val_buf, _ = collect_replay_buffer(
        CollectionConfig(
            env_id=env_id,
            difficulty=difficulty,
            total_steps=val_steps,
            n_workers=max(1, min(n_workers, 4)),
            seed=seed + 50_000,  # Disjoint episode seeds for clean validation split
        )
    )

    ds_dir.mkdir(parents=True, exist_ok=True)
    train_buf.save(train_path)
    val_buf.save(val_path)
    np.save(act_path, action_table)
    dt = time.perf_counter() - t0
    print(f"[dataset] Collected & cached in {dt:.1f}s ({(train_steps + val_steps) / max(dt, 1e-3):.0f} steps/s)")
    print(f"  train stats: {train_buf.stats()}")
    print(f"  val   stats: {val_buf.stats()}")
    return train_buf, val_buf, action_table


def train_world_model(args: argparse.Namespace) -> dict[str, Any]:
    """Run offline Graph-JEPA world model pretraining and return final validation metrics."""
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device("cuda" if (torch.cuda.is_available() and not args.cpu) else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported() and (not args.no_bf16)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    train_buf, val_buf, action_table = load_or_collect_datasets(
        env_id=args.env_id,
        difficulty=args.difficulty,
        train_steps=args.train_steps,
        val_steps=args.val_steps,
        n_workers=args.n_workers,
        cache_dir=Path(args.cache_dir),
        seed=args.seed,
        force_recollect=args.force_recollect,
    )

    num_actions = int(action_table.shape[0])
    cfg = GraphJEPAConfig(
        encoder=GraphEncoderConfig(
            d_model=args.d_model,
            latent_dim=args.latent_dim,
            n_heads=args.n_heads,
            n_layers=args.n_layers,
        ),
        num_actions=num_actions,
        lambda_sigreg=args.lambda_sigreg,
        beta_node_pred=args.beta_node_pred,
        lambda_risk=args.lambda_risk,
        sigreg_slices=args.sigreg_slices,
    )
    model = GraphJEPAWorldModel(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"[model] GraphJEPAWorldModel | params={n_params:,} ({n_params / 1e6:.2f}M) "
        f"| device={device} | bf16={use_bf16} | actions={num_actions}"
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    rng = np.random.default_rng(args.seed + 7)
    ckpt_path = Path(args.save_path)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    best_val_rho = float("inf")
    final_val: dict[str, float] = {}
    t_start = time.perf_counter()

    # Initial untrained baseline metrics
    init_val = evaluate_world_model(
        model, val_buf, action_table, args.horizon, device, use_bf16=use_bf16
    )
    print(
        f"[step     0] val rho_mae@1={init_val['val/rho_mae@k=1']:.4f} "
        f"rho_mae@{args.horizon}={init_val[f'val/rho_mae@k={args.horizon}']:.4f} "
        f"(persist@1={init_val['val/persist_rho_mae@k=1']:.4f}, "
        f"persist@{args.horizon}={init_val[f'val/persist_rho_mae@k={args.horizon}']:.4f}) | "
        f"done_auc={init_val['val/done_auroc']:.3f} | std={init_val['val/latent/std_mean']:.3f} "
        f"erank={init_val['val/latent/effective_rank']:.1f}/{args.latent_dim}"
    )

    model.train()
    for step in range(1, args.updates + 1):
        lr = _cosine_lr(step - 1, args.updates, args.warmup_steps, args.lr, args.min_lr)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        batch = train_buf.sample_sequences(
            batch_size=args.batch_size,
            horizon=args.horizon,
            action_node_table=action_table,
            device=device,
            risky_frac=args.risky_frac,
            rng=rng,
        )

        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            loss, tr_metrics = model.compute_world_model_loss(**batch)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()

        if step % args.eval_every == 0 or step == args.updates:
            elapsed = time.perf_counter() - t_start
            val = evaluate_world_model(
                model, val_buf, action_table, args.horizon, device, use_bf16=use_bf16
            )
            final_val = val
            sps = step / max(elapsed, 1e-6)
            print(
                f"[step {step:5d}/{args.updates} | {elapsed:5.1f}s | {sps:4.1f} upd/s] "
                f"tr_tot={tr_metrics['loss/total']:.3f} tr_pz={tr_metrics['loss/pred_z']:.3f} "
                f"tr_sig={tr_metrics['loss/sigreg']:.2f} | "
                f"val rho@1={val['val/rho_mae@k=1']:.4f} rho@{args.horizon}={val[f'val/rho_mae@k={args.horizon}']:.4f} "
                f"(persist@{args.horizon}={val[f'val/persist_rho_mae@k={args.horizon}']:.4f}) | "
                f"done_auc={val['val/done_auroc']:.3f} ap={val['val/done_ap']:.3f} | "
                f"std={val['val/latent/std_mean']:.3f} erank={val['val/latent/effective_rank']:.1f}/{args.latent_dim}"
            )

            if val["val/rho_mae_mean"] < best_val_rho:
                best_val_rho = val["val/rho_mae_mean"]
                torch.save(
                    {
                        "model_state_dict": model.state_dict(),
                        "config": dataclasses.asdict(cfg),
                        "env_id": args.env_id,
                        "difficulty": args.difficulty,
                        "action_node_table": action_table,
                        "step": step,
                        "val_metrics": val,
                    },
                    ckpt_path,
                )

    if device.type == "cuda":
        peak_mb = torch.cuda.max_memory_allocated(device) / (1024**2)
        print(f"[done] Saved best checkpoint to {ckpt_path} | peak VRAM: {peak_mb:.1f} MiB")
    else:
        print(f"[done] Saved best checkpoint to {ckpt_path}")

    return {"best_val_rho_mae": best_val_rho, "final_val": final_val, "checkpoint": str(ckpt_path)}


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Pretrain Action-Conditioned Graph-JEPA World Model")
    p.add_argument("--env-id", type=str, default="bus14")
    p.add_argument("--difficulty", type=int, default=0)
    p.add_argument("--train-steps", type=int, default=25_000)
    p.add_argument("--val-steps", type=int, default=4_000)
    p.add_argument("--n-workers", type=int, default=8)
    p.add_argument("--force-recollect", action="store_true")
    p.add_argument("--cache-dir", type=str, default="checkpoint/datasets")
    p.add_argument("--save-path", type=str, default="checkpoint/graph_jepa_bus14_d0_wm.pt")

    # Model
    p.add_argument("--d-model", type=int, default=128)
    p.add_argument("--latent-dim", type=int, default=64)
    p.add_argument("--n-heads", type=int, default=4)
    p.add_argument("--n-layers", type=int, default=3)
    p.add_argument("--lambda-sigreg", type=float, default=0.025)
    p.add_argument("--beta-node-pred", type=float, default=0.25)
    p.add_argument("--lambda-risk", type=float, default=5.0)
    p.add_argument("--sigreg-slices", type=int, default=256)

    # Optimization
    p.add_argument("--horizon", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--updates", type=int, default=1500)
    p.add_argument("--eval-every", type=int, default=250)
    p.add_argument("--warmup-steps", type=int, default=100)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--min-lr", type=float, default=5e-5)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--risky-frac", type=float, default=0.30)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--no-bf16", action="store_true")
    return p


if __name__ == "__main__":
    train_world_model(build_arg_parser().parse_args())
