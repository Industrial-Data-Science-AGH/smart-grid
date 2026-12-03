"""Head-to-head survival and RL2Grid reward benchmark on identical Grid2Op chronics.

Compares:
- ``DoNothing``: zero intervention baseline
- ``GraphJEPA-MPC``: pure latent multi-step planning (0 simulator calls)
- ``GraphJEPA-MPC+Shield``: latent planning + 1-step AC-PF safety shield on top-K
- ``Greedy1StepSim``: brute-force 1-step ``obs.simulate`` over all actions (upper-bound ref)

Usage:
    python -m core.evaluation.benchmark --ckpt checkpoint/graph_jepa_bus14_d0_wm.pt --episodes 15
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from typing import Protocol

import numpy as np
import torch

from core.agents.graph_jepa import (
    LatentMPCPlanner,
    MPCConfig,
    load_world_model_checkpoint,
)
from core.envs import GridGraph, RL2GridEnvConfig, RL2GridGraphEnv
from core.training.train_ppo_baseline import extract_flat_obs, load_ppo_baseline


class GridController(Protocol):
    name: str

    def act(self, graph: GridGraph, env: RL2GridGraphEnv) -> tuple[int, bool, float, int]:
        """Return ``(action_id, triggered_sys2, latency_ms, n_sim_calls)``."""


class DoNothingController:
    name = "DoNothing"

    def act(self, graph: GridGraph, env: RL2GridGraphEnv) -> tuple[int, bool, float, int]:
        return 0, False, 0.0, 0


class GreedySimulateController:
    """Brute-force 1-step AC-PF oracle simulating every action when rho >= trigger."""

    def __init__(self, rho_trigger: float = 0.85) -> None:
        self.name = "Greedy1StepSim(all)"
        self.rho_trigger = rho_trigger

    def act(self, graph: GridGraph, env: RL2GridGraphEnv) -> tuple[int, bool, float, int]:
        if graph.max_rho < self.rho_trigger:
            return 0, False, 0.0, 0
        t0 = time.perf_counter()
        best_a = 0
        best_rho = float("inf")
        n_sims = 0
        for aid in range(env.num_actions):
            sim_g, _, sim_done = env.simulate_action(aid)
            n_sims += 1
            if not sim_done and sim_g is not None and sim_g.max_rho < best_rho:
                best_rho = sim_g.max_rho
                best_a = aid
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return best_a, True, dt_ms, n_sims


class GraphJEPAController:
    def __init__(self, name: str, planner: LatentMPCPlanner) -> None:
        self.name = name
        self.planner = planner

    def act(self, graph: GridGraph, env: RL2GridGraphEnv) -> tuple[int, bool, float, int]:
        res = self.planner.plan(graph, env=env)
        return res.action_id, res.triggered_system2, res.latency_ms, res.n_sim_calls


class GraphJEPAPolicyController:
    """Fast System 1 + Graph-JEPA Policy Head controller (0 rollouts, 0 simulations)."""

    def __init__(
        self,
        model: torch.nn.Module,
        device: torch.device,
        rho_trigger: float = 0.85,
        use_bf16: bool = True,
    ) -> None:
        self.name = "GraphJEPA-Policy (0 sims)"
        self.model = model
        self.model.eval()
        self.device = device
        self.rho_trigger = rho_trigger
        self.use_bf16 = use_bf16 and device.type == "cuda" and torch.cuda.is_bf16_supported()

    @torch.no_grad()
    def act(self, graph: GridGraph, env: RL2GridGraphEnv) -> tuple[int, bool, float, int]:
        if graph.max_rho < self.rho_trigger:
            return 0, False, 0.0, 0
        t0 = time.perf_counter()
        nodes = torch.as_tensor(graph.node_features, dtype=torch.float32, device=self.device).unsqueeze(0)
        edges = torch.as_tensor(graph.edge_features, dtype=torch.float32, device=self.device).unsqueeze(0)
        emask = torch.as_tensor(graph.edge_mask, dtype=torch.bool, device=self.device).unsqueeze(0)
        with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=self.use_bf16):
            _, z_0, _ = self.model.encode(nodes, edges, emask)
            logits, _ = self.model.policy_and_value(z_0)
        action_id = int(logits.argmax(dim=-1).item())
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return action_id, True, dt_ms, 0


class GraphJEPAPolicyShieldController:
    """Fast System 1 + Graph-JEPA Policy top-K + 1-step obs.simulate() Safety Shield."""

    def __init__(
        self,
        model: torch.nn.Module,
        device: torch.device,
        rho_trigger: float = 0.85,
        shield_top_k: int = 5,
        use_bf16: bool = True,
    ) -> None:
        self.name = f"GraphJEPA-Pol+Shield(K={shield_top_k})"
        self.model = model
        self.model.eval()
        self.device = device
        self.rho_trigger = rho_trigger
        self.shield_top_k = shield_top_k
        self.use_bf16 = use_bf16 and device.type == "cuda" and torch.cuda.is_bf16_supported()

    @torch.no_grad()
    def act(self, graph: GridGraph, env: RL2GridGraphEnv) -> tuple[int, bool, float, int]:
        if graph.max_rho < self.rho_trigger:
            return 0, False, 0.0, 0
        t0 = time.perf_counter()
        nodes = torch.as_tensor(graph.node_features, dtype=torch.float32, device=self.device).unsqueeze(0)
        edges = torch.as_tensor(graph.edge_features, dtype=torch.float32, device=self.device).unsqueeze(0)
        emask = torch.as_tensor(graph.edge_mask, dtype=torch.bool, device=self.device).unsqueeze(0)
        with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=self.use_bf16):
            _, z_0, _ = self.model.encode(nodes, edges, emask)
            logits, _ = self.model.policy_and_value(z_0)

        topk = torch.topk(logits.squeeze(0), k=min(self.shield_top_k, logits.shape[-1])).indices.cpu().tolist()
        if 0 not in topk:
            topk.append(0)

        best_a = 0
        best_rho = float("inf")
        n_sims = 0
        for aid in topk:
            sg, _, sd = env.simulate_action(int(aid))
            n_sims += 1
            if (not sd) and sg is not None and sg.max_rho < best_rho:
                best_rho = float(sg.max_rho)
                best_a = int(aid)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return best_a, True, dt_ms, n_sims


class RL2GridPPOController:
    """Fair RL2Grid flat-MLP PPO baseline controller (System 1 idle + PPO at rho >= trigger)."""

    def __init__(self, ckpt_path: str, device: torch.device, rho_trigger: float = 0.85) -> None:
        self.name = "RL2Grid-PPO (MLP, 0 sims)"
        self.agent, self.rms, _ = load_ppo_baseline(ckpt_path, device=device)
        self.device = device
        self.rho_trigger = rho_trigger

    @torch.no_grad()
    def act(self, graph: GridGraph, env: RL2GridGraphEnv) -> tuple[int, bool, float, int]:
        if graph.max_rho < self.rho_trigger:
            return 0, False, 0.0, 0
        t0 = time.perf_counter()
        vec = self.rms.normalize(extract_flat_obs(env.current_obs))
        x = torch.as_tensor(vec, dtype=torch.float32, device=self.device).unsqueeze(0)
        aid = int(self.agent.get_eval_action(x).item())
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return aid, True, dt_ms, 0


@dataclass
class AgentBenchmarkResult:
    name: str
    mean_survival_pct: float
    median_survival_pct: float
    full_completion_pct: float
    mean_steps: float
    mean_return: float
    mean_overload_rew: float
    mean_margin_rew: float
    sys2_trigger_pct: float
    mean_latency_ms: float
    mean_sys2_latency_ms: float
    mean_sim_calls_per_sys2: float


def evaluate_controller(
    controller: GridController,
    env: RL2GridGraphEnv,
    episode_ids: list[int],
    max_steps: int = 0,
) -> AgentBenchmarkResult:
    """Run ``controller`` deterministically on the exact chronics listed in ``episode_ids``."""
    survivals: list[float] = []
    steps_list: list[int] = []
    returns: list[float] = []
    ovf_rews: list[float] = []
    margin_rews: list[float] = []

    total_steps = 0
    total_sys2 = 0
    total_lat_ms = 0.0
    total_sys2_lat_ms = 0.0
    total_sim_calls = 0

    for ep_id in episode_ids:
        env.g2op_env.set_id(ep_id)
        graph, _ = env.reset()
        ep_max = int(env.g2op_env.chronics_handler.max_episode_duration())
        limit = min(ep_max, max_steps) if max_steps > 0 else ep_max

        ep_ret = 0.0
        ep_ovf = 0.0
        ep_margin = 0.0
        ep_steps = 0

        for _ in range(limit):
            action_id, is_sys2, lat_ms, n_sims = controller.act(graph, env)
            graph, reward, done, info = env.step(action_id)

            ep_steps += 1
            ep_ret += reward
            rews = info.get("rewards", {})
            ep_ovf += float(rews.get("overloadReward", 0.0))
            ep_margin += float(rews.get("lineMarginReward", 0.0))

            total_steps += 1
            total_lat_ms += lat_ms
            if is_sys2:
                total_sys2 += 1
                total_sys2_lat_ms += lat_ms
                total_sim_calls += n_sims

            if done:
                break

        survivals.append(100.0 * ep_steps / max(limit, 1))
        steps_list.append(ep_steps)
        returns.append(ep_ret)
        ovf_rews.append(ep_ovf)
        margin_rews.append(ep_margin)

    return AgentBenchmarkResult(
        name=controller.name,
        mean_survival_pct=float(np.mean(survivals)),
        median_survival_pct=float(np.median(survivals)),
        full_completion_pct=float(100.0 * np.mean([s >= 99.9 for s in survivals])),
        mean_steps=float(np.mean(steps_list)),
        mean_return=float(np.mean(returns)),
        mean_overload_rew=float(np.mean(ovf_rews)),
        mean_margin_rew=float(np.mean(margin_rews)),
        sys2_trigger_pct=100.0 * total_sys2 / max(total_steps, 1),
        mean_latency_ms=total_lat_ms / max(total_steps, 1),
        mean_sys2_latency_ms=total_sys2_lat_ms / max(total_sys2, 1),
        mean_sim_calls_per_sys2=total_sim_calls / max(total_sys2, 1),
    )


def run_benchmark(args: argparse.Namespace) -> list[AgentBenchmarkResult]:
    device = torch.device("cuda" if (torch.cuda.is_available() and not args.cpu) else "cpu")
    model, action_table, payload = load_world_model_checkpoint(args.ckpt, device=device)

    env_id = str(payload.get("env_id", args.env_id))
    difficulty = int(payload.get("difficulty", args.difficulty))

    env = RL2GridGraphEnv(
        RL2GridEnvConfig(
            env_id=env_id,
            difficulty=difficulty,
            seed=args.seed,
            eval_env=True,
            with_forecast=True,
            optimize_mem=True,
            shuffle_chronics=False,
        )
    )

    episode_ids = list(range(args.start_chronic, args.start_chronic + args.episodes))
    print(
        f"[benchmark] env={env_id} (d={difficulty}, actions={env.num_actions}) "
        f"| episodes={len(episode_ids)} (chronics {episode_ids[0]}..{episode_ids[-1]}) "
        f"| max_steps={args.max_steps or env.max_episode_steps} | device={device}"
    )

    pure_planner = LatentMPCPlanner(
        model,
        action_table,
        cfg=MPCConfig(
            horizon=args.horizon,
            rho_trigger=args.rho_trigger,
            use_shield=False,
        ),
        device=device,
    )
    shield_planner = LatentMPCPlanner(
        model,
        action_table,
        cfg=MPCConfig(
            horizon=args.horizon,
            rho_trigger=args.rho_trigger,
            use_shield=True,
            shield_top_k=args.shield_top_k,
        ),
        device=device,
    )

    controllers: list[GridController] = [
        DoNothingController(),
    ]
    if args.ppo_ckpt:
        controllers.append(RL2GridPPOController(args.ppo_ckpt, device=device, rho_trigger=args.rho_trigger))
    controllers.extend(
        [
            GraphJEPAPolicyController(model, device=device, rho_trigger=args.rho_trigger),
            GraphJEPAController("GraphJEPA-MPC (pure)", pure_planner),
            GraphJEPAPolicyShieldController(
                model,
                device=device,
                rho_trigger=args.rho_trigger,
                shield_top_k=args.shield_top_k,
            ),
            GraphJEPAController(f"GraphJEPA-MPC+Shield(K={args.shield_top_k})", shield_planner),
        ]
    )
    if not args.skip_greedy:
        controllers.append(GreedySimulateController(rho_trigger=args.rho_trigger))

    results: list[AgentBenchmarkResult] = []
    try:
        for ctrl in controllers:
            t0 = time.perf_counter()
            res = evaluate_controller(ctrl, env, episode_ids, max_steps=args.max_steps)
            dt = time.perf_counter() - t0
            results.append(res)
            print(
                f"  {res.name:<28s} | surv={res.mean_survival_pct:6.2f}% (med {res.median_survival_pct:5.1f}%, "
                f"full {res.full_completion_pct:5.1f}%) | steps={res.mean_steps:7.1f} | "
                f"ret={res.mean_return:8.1f} | ovf={res.mean_overload_rew:7.1f} | "
                f"sys2={res.sys2_trigger_pct:4.1f}% ({res.mean_sys2_latency_ms:5.2f} ms/sys2, "
                f"{res.mean_sim_calls_per_sys2:4.1f} sims/sys2) | wall={dt:.1f}s"
            )
    finally:
        env.close()

    return results


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Benchmark Graph-JEPA MPC controllers on Grid2Op chronics")
    p.add_argument("--ckpt", type=str, default="checkpoint/graph_jepa_bus14_d0_wm.pt")
    p.add_argument("--ppo-ckpt", type=str, default="", help="Optional RL2Grid-PPO baseline checkpoint")
    p.add_argument("--env-id", type=str, default="bus14")
    p.add_argument("--difficulty", type=int, default=0)
    p.add_argument("--episodes", type=int, default=15)
    p.add_argument("--start-chronic", type=int, default=0)
    p.add_argument("--max-steps", type=int, default=0, help="0 = full chronic duration")
    p.add_argument("--horizon", type=int, default=5)
    p.add_argument("--rho-trigger", type=float, default=0.85)
    p.add_argument("--shield-top-k", type=int, default=5)
    p.add_argument("--skip-greedy", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--cpu", action="store_true")
    return p


if __name__ == "__main__":
    run_benchmark(build_arg_parser().parse_args())
