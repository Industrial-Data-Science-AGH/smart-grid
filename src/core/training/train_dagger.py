"""Online DAgger / Dyna Counterfactual Refinement for Graph-JEPA.

Eliminates covariate shift by rolling out the *current* trained Graph-JEPA agent
on training chronics (30..1003, strictly disjoint from val 15..29 and test 0..14),
mining stressed & failure-prone on-policy states, computing exact counterfactual
action labels via ``obs.simulate()``, aggregating with historical anchors, and
fine-tuning Graph-JEPA + Policy on RTX 4070.

Usage:
    python -m core.training.train_dagger --init-ckpt checkpoint/graph_jepa_bus14_d0_causal.pt --rounds 2
"""

from __future__ import annotations

import argparse
import dataclasses
import math
import multiprocessing as mp
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from core.agents.graph_jepa import load_world_model_checkpoint
from core.envs.graph_obs import EDGE_FEATURE_DIM, NODE_FEATURE_DIM
from core.envs.rl2grid_env import RL2GridEnvConfig, RL2GridGraphEnv
from core.training.counterfactual import (
    CounterfactualDataset,
    concat_counterfactual_datasets,
)
from core.training.train_counterfactual import (
    compute_counterfactual_loss,
    evaluate_counterfactual,
    load_or_collect_cf,
)
from core.training.train_world_model import load_or_collect_datasets


@dataclass(frozen=True)
class OnPolicyCollectConfig:
    ckpt_path: str
    env_id: str = "bus14"
    difficulty: int = 0
    num_anchors: int = 1500
    n_workers: int = 10
    n_next_branches: int = 6
    rho_trigger: float = 0.85
    mistake_rho_margin: float = 0.025
    keep_good_prob: float = 0.35
    onpolicy_step_prob: float = 0.70
    max_ep_len: int = 2500
    chronic_start: int = 30
    chronic_end: int = 1004
    seed: int = 500


def _dagger_worker(
    args: tuple[int, int, OnPolicyCollectConfig],
) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    """Run current Graph-JEPA on-policy on CPU and mine stressed/mistake counterfactuals."""
    worker_id, target_anchors, cfg = args
    torch.set_num_threads(1)
    rng = np.random.default_rng(cfg.seed + worker_id * 7919)

    model, _, _ = load_world_model_checkpoint(cfg.ckpt_path, device="cpu")
    model.eval()

    env = RL2GridGraphEnv(
        RL2GridEnvConfig(
            env_id=cfg.env_id,
            difficulty=cfg.difficulty,
            seed=cfg.seed + worker_id * 197,
            with_forecast=True,
            optimize_mem=True,
            shuffle_chronics=False,
        )
    )

    n_nodes = env.n_nodes
    num_actions = env.num_actions
    b_next = cfg.n_next_branches
    n_chronics_total = len(env.g2op_env.chronics_handler.subpaths)
    c_lo = max(0, cfg.chronic_start)
    c_hi = min(n_chronics_total, cfg.chronic_end)

    anchor_nodes = np.zeros((target_anchors, n_nodes, NODE_FEATURE_DIM), dtype=np.float16)
    anchor_edges = np.zeros((target_anchors, n_nodes, n_nodes, EDGE_FEATURE_DIM), dtype=np.float16)
    anchor_emasks = np.zeros((target_anchors, n_nodes, n_nodes), dtype=bool)
    anchor_max_rho = np.zeros((target_anchors,), dtype=np.float32)

    sim_max_rho = np.zeros((target_anchors, num_actions), dtype=np.float32)
    sim_ovf_frac = np.zeros((target_anchors, num_actions), dtype=np.float32)
    sim_reward = np.zeros((target_anchors, num_actions), dtype=np.float32)
    sim_done = np.zeros((target_anchors, num_actions), dtype=bool)

    branch_act_ids = np.zeros((target_anchors, b_next), dtype=np.int32)
    branch_nodes = np.zeros((target_anchors, b_next, n_nodes, NODE_FEATURE_DIM), dtype=np.float16)
    branch_edges = np.zeros((target_anchors, b_next, n_nodes, n_nodes, EDGE_FEATURE_DIM), dtype=np.float16)
    branch_emasks = np.zeros((target_anchors, b_next, n_nodes, n_nodes), dtype=bool)
    branch_valid = np.zeros((target_anchors, b_next), dtype=bool)

    collected = 0
    total_stressed = 0
    total_mistakes = 0
    total_unsafe_agent = 0

    try:
        with torch.no_grad():
            while collected < target_anchors:
                cid = int(rng.integers(c_lo, c_hi))
                env.g2op_env.set_id(cid)
                graph, _ = env.reset()

                for _ in range(cfg.max_ep_len):
                    if collected >= target_anchors:
                        break

                    if graph.max_rho < cfg.rho_trigger:
                        graph, _, done, _ = env.step(0)
                        if done:
                            break
                        continue

                    total_stressed += 1

                    # Query current Graph-JEPA policy on this real on-policy stressed state
                    nf = torch.from_numpy(graph.node_features).unsqueeze(0)
                    ef = torch.from_numpy(graph.edge_features).unsqueeze(0)
                    em = torch.from_numpy(graph.edge_mask).unsqueeze(0)
                    _, z_0, _ = model.encode(nf, ef, em)
                    logits, _ = model.policy_and_value(z_0)
                    agent_action = int(logits.argmax(dim=-1).item())

                    # Ground-truth counterfactual evaluation across all actions at this exact state
                    rhos = np.full((num_actions,), 3.0, dtype=np.float32)
                    ovfs = np.ones((num_actions,), dtype=np.float32)
                    rews = np.full((num_actions,), -5.0, dtype=np.float32)
                    dones = np.ones((num_actions,), dtype=bool)
                    sim_graphs: list[Any] = [None] * num_actions

                    for aid in range(num_actions):
                        sg, sr, sd = env.simulate_action(aid)
                        dones[aid] = sd
                        rews[aid] = sr
                        if (not sd) and sg is not None:
                            rhos[aid] = min(float(sg.max_rho), 3.0)
                            ovfs[aid] = float(sg.overload_frac)
                            sim_graphs[aid] = sg

                    safe_order = np.argsort(np.where(dones, 1e6 + rhos, rhos))
                    oracle_best = int(safe_order[0])
                    oracle_rho = float(rhos[oracle_best])

                    agent_unsafe = bool(dones[agent_action])
                    agent_gap = (2.0 if agent_unsafe else float(rhos[agent_action])) - oracle_rho
                    is_mistake = agent_unsafe or (agent_gap >= cfg.mistake_rho_margin)

                    if agent_unsafe:
                        total_unsafe_agent += 1
                    if is_mistake:
                        total_mistakes += 1

                    # Always record hard mistake states; subsample already-correct states for balance
                    if is_mistake or (rng.random() < cfg.keep_good_prob):
                        idx = collected
                        anchor_nodes[idx] = graph.node_features.astype(np.float16)
                        anchor_edges[idx] = graph.edge_features.astype(np.float16)
                        anchor_emasks[idx] = graph.edge_mask
                        anchor_max_rho[idx] = float(graph.max_rho)
                        sim_max_rho[idx] = rhos
                        sim_ovf_frac[idx] = ovfs
                        sim_reward[idx] = rews
                        sim_done[idx] = dones

                        # Store branches: top-2 oracle + agent's chosen action + action 0 + random
                        chosen: list[int] = [int(a) for a in safe_order[:2]]
                        for special in (agent_action, 0):
                            if special not in chosen:
                                chosen.append(special)
                        while len(chosen) < b_next:
                            ra = int(rng.integers(0, num_actions))
                            if ra not in chosen:
                                chosen.append(ra)
                        chosen = chosen[:b_next]

                        for j, aid in enumerate(chosen):
                            branch_act_ids[idx, j] = aid
                            sg = sim_graphs[aid]
                            if (not dones[aid]) and sg is not None:
                                branch_nodes[idx, j] = sg.node_features.astype(np.float16)
                                branch_edges[idx, j] = sg.edge_features.astype(np.float16)
                                branch_emasks[idx, j] = sg.edge_mask
                                branch_valid[idx, j] = True

                        collected += 1

                    # DAgger transition: mostly execute own agent if safe so we stay on-policy;
                    # fall back to oracle when agent would immediately blackout so we explore deeper states
                    if (not agent_unsafe) and (rng.random() < cfg.onpolicy_step_prob):
                        next_aid = agent_action
                    elif not dones[oracle_best]:
                        next_aid = oracle_best
                    else:
                        next_aid = 0

                    graph, _, done, _ = env.step(next_aid)
                    if done:
                        break
    finally:
        env.close()

    diag = {
        "stressed": float(total_stressed),
        "mistakes": float(total_mistakes),
        "unsafe_agent": float(total_unsafe_agent),
    }
    data = {
        "anchor_nodes": anchor_nodes,
        "anchor_edges": anchor_edges,
        "anchor_edge_masks": anchor_emasks,
        "anchor_max_rho": anchor_max_rho,
        "sim_max_rho": sim_max_rho,
        "sim_overload_frac": sim_ovf_frac,
        "sim_reward": sim_reward,
        "sim_done": sim_done,
        "branch_action_ids": branch_act_ids,
        "branch_next_nodes": branch_nodes,
        "branch_next_edges": branch_edges,
        "branch_next_emasks": branch_emasks,
        "branch_valid": branch_valid,
    }
    return data, diag


def collect_onpolicy_counterfactual(
    cfg: OnPolicyCollectConfig,
) -> tuple[CounterfactualDataset, dict[str, float]]:
    """Collect mistake-enriched on-policy counterfactual anchors across parallel CPU workers."""
    n_workers = max(1, min(cfg.n_workers, cfg.num_anchors))
    base = cfg.num_anchors // n_workers
    rem = cfg.num_anchors % n_workers
    tasks = [(wid, base + (1 if wid < rem else 0), cfg) for wid in range(n_workers)]

    if n_workers == 1:
        results = [_dagger_worker(tasks[0])]
    else:
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=n_workers) as pool:
            results = pool.map(_dagger_worker, tasks)

    keys = list(results[0][0].keys())
    merged = {k: np.concatenate([r[0][k] for r in results], axis=0) for k in keys}
    tot_stressed = sum(r[1]["stressed"] for r in results)
    tot_mistakes = sum(r[1]["mistakes"] for r in results)
    tot_unsafe = sum(r[1]["unsafe_agent"] for r in results)
    diag = {
        "total_stressed_visited": tot_stressed,
        "mistake_rate_pct": 100.0 * tot_mistakes / max(tot_stressed, 1.0),
        "unsafe_rate_pct": 100.0 * tot_unsafe / max(tot_stressed, 1.0),
    }
    return CounterfactualDataset(**merged), diag


def _cosine_lr(step: int, total_steps: int, warmup_steps: int, base_lr: float, min_lr: float) -> float:
    if step < warmup_steps:
        return base_lr * float(step + 1) / float(max(warmup_steps, 1))
    progress = float(step - warmup_steps) / float(max(total_steps - warmup_steps, 1))
    return min_lr + (base_lr - min_lr) * 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))


def run_dagger(args: argparse.Namespace) -> dict[str, Any]:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device("cuda" if (torch.cuda.is_available() and not args.cpu) else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported() and (not args.no_bf16)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    # Load Round-0 cached counterfactual train + unseen val (chronics 15..29) + multi-step seq buffer
    base_cf, val_cf, act_table = load_or_collect_cf(
        env_id=args.env_id,
        difficulty=args.difficulty,
        train_anchors=args.base_train_anchors,
        val_anchors=args.val_anchors,
        n_workers=args.n_workers,
        cache_dir=Path(args.cache_dir),
        seed=100,
        force_recollect=False,
    )
    seq_buf, _, _ = load_or_collect_datasets(
        env_id=args.env_id,
        difficulty=args.difficulty,
        train_steps=30_000,
        val_steps=5_000,
        n_workers=args.n_workers,
        cache_dir=Path(args.cache_dir),
        seed=42,
        force_recollect=False,
    )

    model, _, payload = load_world_model_checkpoint(args.init_ckpt, device=device)
    cfg = model.cfg

    current_ckpt = Path(args.init_ckpt)
    save_path = Path(args.save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    history_datasets: list[CounterfactualDataset] = [base_cf]
    rng = np.random.default_rng(args.seed + 31)

    init_val = evaluate_counterfactual(model, val_cf, act_table, device, use_bf16=use_bf16)
    print(
        f"[round 0 init] cf_rho={init_val['val_cf/rho_mae']:.4f} "
        f"mpc_gap@1={init_val['val_cf/mpc_top1_rho_gap']:.4f} (safe={init_val['val_cf/mpc_top1_safe_pct']:.1f}%) "
        f"mpc_gap@5={init_val['val_cf/mpc_top5_rho_gap']:.4f} | "
        f"pol_gap@1={init_val['val_cf/pol_top1_rho_gap']:.4f} (safe={init_val['val_cf/pol_top1_safe_pct']:.1f}%) | "
        f"auc={init_val['val_cf/done_auroc']:.3f} std={init_val['val_cf/std']:.2f} erank={init_val['val_cf/erank']:.1f}"
    )

    last_val = init_val
    for r in range(1, args.rounds + 1):
        t_col = time.perf_counter()
        print(
            f"\n[DAgger Round {r}/{args.rounds}] Collecting {args.anchors_per_round:,} on-policy "
            f"mistake-enriched anchors from {current_ckpt.name} (chronics 30..1003, {args.n_workers} workers)..."
        )
        fresh_cf, diag = collect_onpolicy_counterfactual(
            OnPolicyCollectConfig(
                ckpt_path=str(current_ckpt),
                env_id=args.env_id,
                difficulty=args.difficulty,
                num_anchors=args.anchors_per_round,
                n_workers=args.n_workers,
                seed=args.seed + r * 1000,
            )
        )
        dt_col = time.perf_counter() - t_col
        print(
            f"[DAgger Round {r}] Collected {len(fresh_cf):,} anchors in {dt_col:.1f}s | "
            f"on-policy mistake_rate={diag['mistake_rate_pct']:.1f}%, "
            f"unsafe_rate={diag['unsafe_rate_pct']:.1f}% | stats={fresh_cf.stats()}"
        )

        # Persist round dataset for reproducibility
        round_ds_path = Path(args.cache_dir) / f"dagger_r{r}_{args.env_id}_d{args.difficulty}.npz"
        fresh_cf.save(round_ds_path)

        hist_pool = concat_counterfactual_datasets(history_datasets)
        history_datasets.append(fresh_cf)

        # Fine-tune on 50% fresh DAgger mistakes + 50% cumulative history + multi-step seq buffer
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        t_tr = time.perf_counter()
        best_round_score = float("inf")
        round_ckpt = save_path.with_name(f"{save_path.stem}_r{r}{save_path.suffix}")

        n_fresh = max(1, args.cf_batch_size // 2)
        n_hist = args.cf_batch_size - n_fresh

        model.train()
        for step in range(1, args.updates_per_round + 1):
            lr = _cosine_lr(step - 1, args.updates_per_round, args.warmup_steps, args.lr, args.min_lr)
            for pg in optimizer.param_groups:
                pg["lr"] = lr

            b_fresh = fresh_cf.sample_batch(n_fresh, act_table, device=device, rng=rng)
            b_hist = hist_pool.sample_batch(n_hist, act_table, device=device, rng=rng)
            cf_batch = {
                k: (b_fresh[k] if k == "action_node_table" else torch.cat([b_fresh[k], b_hist[k]], dim=0))
                for k in b_fresh
            }

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                cf_loss, _ = compute_counterfactual_loss(model, cf_batch)
                total_loss = cf_loss
                if args.seq_weight > 0.0:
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

            if step % args.eval_every == 0 or step == args.updates_per_round:
                elapsed = time.perf_counter() - t_tr
                val = evaluate_counterfactual(model, val_cf, act_table, device, use_bf16=use_bf16)
                last_val = val
                sps = step / max(elapsed, 1e-6)
                print(
                    f"  [R{r} step {step:4d}/{args.updates_per_round} | {elapsed:5.1f}s | {sps:4.1f} upd/s] "
                    f"cf_rho={val['val_cf/rho_mae']:.4f} "
                    f"mpc_gap@1={val['val_cf/mpc_top1_rho_gap']:.4f} (safe={val['val_cf/mpc_top1_safe_pct']:.1f}%) "
                    f"mpc_gap@5={val['val_cf/mpc_top5_rho_gap']:.4f} | "
                    f"pol_gap@1={val['val_cf/pol_top1_rho_gap']:.4f} (safe={val['val_cf/pol_top1_safe_pct']:.1f}%) | "
                    f"auc={val['val_cf/done_auroc']:.3f} std={val['val_cf/std']:.2f} erank={val['val_cf/erank']:.1f}"
                )

                score = val["val_cf/mpc_top1_rho_gap"] + val["val_cf/pol_top1_rho_gap"]
                if score < best_round_score:
                    best_round_score = score
                    ckpt_obj = {
                        "model_state_dict": model.state_dict(),
                        "config": dataclasses.asdict(cfg),
                        "env_id": args.env_id,
                        "difficulty": args.difficulty,
                        "action_node_table": act_table,
                        "round": r,
                        "step": step,
                        "val_metrics": val,
                    }
                    torch.save(ckpt_obj, round_ckpt)
                    torch.save(ckpt_obj, save_path)

        # Reload best checkpoint of this round for next round's on-policy collection
        model, _, _ = load_world_model_checkpoint(str(round_ckpt), device=device)
        current_ckpt = round_ckpt

    print(f"\n[done] Saved DAgger-refined Graph-JEPA checkpoint to {save_path}")
    return {"final_val": last_val, "checkpoint": str(save_path)}


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Online DAgger/Dyna Counterfactual Refinement for Graph-JEPA")
    p.add_argument("--env-id", type=str, default="bus14")
    p.add_argument("--difficulty", type=int, default=0)
    p.add_argument("--init-ckpt", type=str, default="checkpoint/graph_jepa_bus14_d0_causal.pt")
    p.add_argument("--save-path", type=str, default="checkpoint/graph_jepa_bus14_d0_dagger.pt")
    p.add_argument("--cache-dir", type=str, default="checkpoint/datasets")

    p.add_argument("--base-train-anchors", type=int, default=2000)
    p.add_argument("--val-anchors", type=int, default=300)
    p.add_argument("--rounds", type=int, default=2)
    p.add_argument("--anchors-per-round", type=int, default=1500)
    p.add_argument("--updates-per-round", type=int, default=1000)
    p.add_argument("--eval-every", type=int, default=250)
    p.add_argument("--n-workers", type=int, default=10)

    p.add_argument("--cf-batch-size", type=int, default=16)
    p.add_argument("--seq-batch-size", type=int, default=64)
    p.add_argument("--seq-weight", type=float, default=0.35)
    p.add_argument("--horizon", type=int, default=5)
    p.add_argument("--warmup-steps", type=int, default=50)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--min-lr", type=float, default=2e-5)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=500)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--no-bf16", action="store_true")
    return p


if __name__ == "__main__":
    run_dagger(build_arg_parser().parse_args())
