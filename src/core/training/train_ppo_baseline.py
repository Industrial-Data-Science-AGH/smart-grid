"""Fair, leak-free RL2Grid-architecture PPO baseline for head-to-head comparison.

Mirrors ``third_party/RL2Grid/alg/ppo`` (flat MLP observation vector from
``scenario.json`` default+topology attributes, running observation normalization,
actor [256, 128, 64] / critic [512, 256, 128] with Tanh & orthogonal init,
idle heuristic at ``rho < rho_trigger``), while strictly training ONLY on
chronics 30..1003 so benchmark evaluation on chronics 0..14 has zero leakage.

Usage:
    python -m core.training.train_ppo_baseline --total-decisions 120000 --n-envs 8
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

from core.envs.rl2grid_env import RL2GridEnvConfig, RL2GridGraphEnv

# Exact RL2Grid scenario.json (default + topology) flat observation attributes for bus14
FLAT_OBS_ATTRS: tuple[str, ...] = (
    "gen_p",
    "gen_theta",
    "load_p",
    "load_theta",
    "rho",
    "time_before_cooldown_line",
    "topo_vect",
    "line_status",
    "timestep_overflow",
    "time_before_cooldown_sub",
)


def extract_flat_obs(g2op_obs: Any) -> np.ndarray:
    """Extract RL2Grid's flat 1D observation vector directly from a Grid2Op observation."""
    parts = [np.asarray(getattr(g2op_obs, k), dtype=np.float32).ravel() for k in FLAT_OBS_ATTRS]
    vec = np.concatenate(parts, axis=0)
    return np.nan_to_num(vec, nan=0.0, posinf=10.0, neginf=-10.0)


class RunningMeanStd:
    """Welford running normalizer matching Gymnasium's NormalizeObservation."""

    def __init__(self, shape: int, eps: float = 1e-4) -> None:
        self.mean = np.zeros(shape, dtype=np.float64)
        self.var = np.ones(shape, dtype=np.float64)
        self.count = float(eps)

    def update(self, x: np.ndarray) -> None:
        batch_mean = np.mean(x, axis=0)
        batch_var = np.var(x, axis=0)
        batch_count = float(x.shape[0])
        delta = batch_mean - self.mean
        tot_count = self.count + batch_count
        new_mean = self.mean + delta * batch_count / tot_count
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + np.square(delta) * self.count * batch_count / tot_count
        self.mean = new_mean
        self.var = m2 / tot_count
        self.count = tot_count

    def normalize(self, x: np.ndarray) -> np.ndarray:
        out = (x - self.mean.astype(np.float32)) / np.sqrt(self.var.astype(np.float32) + 1e-8)
        return np.clip(out, -10.0, 10.0).astype(np.float32)


def _ortho_linear(in_dim: int, out_dim: int, std: float) -> nn.Linear:
    layer = nn.Linear(in_dim, out_dim)
    nn.init.orthogonal_(layer.weight, gain=std)
    nn.init.zeros_(layer.bias)
    return layer


class RL2GridPPOAgent(nn.Module):
    """Exact RL2Grid MLP PPO Actor-Critic ([256,128,64] actor / [512,256,128] critic, Tanh)."""

    def __init__(
        self,
        obs_dim: int,
        num_actions: int,
        actor_layers: tuple[int, ...] = (256, 128, 64),
        critic_layers: tuple[int, ...] = (512, 256, 128),
    ) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.num_actions = num_actions

        a_mods: list[nn.Module] = []
        prev = obs_dim
        for h in actor_layers:
            a_mods.extend([_ortho_linear(prev, h, np.sqrt(2.0)), nn.Tanh()])
            prev = h
        a_mods.append(_ortho_linear(prev, num_actions, 0.01))
        self.actor = nn.Sequential(*a_mods)

        c_mods: list[nn.Module] = []
        prev = obs_dim
        for h in critic_layers:
            c_mods.extend([_ortho_linear(prev, h, np.sqrt(2.0)), nn.Tanh()])
            prev = h
        c_mods.append(_ortho_linear(prev, 1, 1.0))
        self.critic = nn.Sequential(*c_mods)

    def get_value(self, x: torch.Tensor) -> torch.Tensor:
        return self.critic(x).squeeze(-1)

    def get_action_and_value(
        self,
        x: torch.Tensor,
        action: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        logits = self.actor(x)
        dist = Categorical(logits=logits)
        if action is None:
            action = dist.sample()
        return action, dist.log_prob(action), dist.entropy(), self.critic(x).squeeze(-1)

    def get_eval_action(self, x: torch.Tensor) -> torch.Tensor:
        return self.actor(x).argmax(dim=-1)


def _ppo_env_worker(
    conn: Any,
    worker_id: int,
    env_id: str,
    difficulty: int,
    rho_trigger: float,
    gamma: float,
    chronic_start: int,
    chronic_end: int,
    seed: int,
) -> None:
    """Subprocess worker running an RL2Grid env with idle heuristic at rho < rho_trigger."""
    rng = np.random.default_rng(seed + worker_id * 3571)
    env = RL2GridGraphEnv(
        RL2GridEnvConfig(
            env_id=env_id,
            difficulty=difficulty,
            seed=seed + worker_id * 113,
            with_forecast=False,
            optimize_mem=True,
            shuffle_chronics=False,
        )
    )
    n_chronics = len(env.g2op_env.chronics_handler.subpaths)
    c_lo = max(0, chronic_start)
    c_hi = min(n_chronics, chronic_end)
    g2op = env.g2op_env
    actions_list = env._actions
    do_nothing = actions_list[0]
    max_ep_steps = float(max(env.max_episode_steps, 1))

    def _reset_until_risky() -> tuple[np.ndarray, int]:
        raw_steps = 0
        while True:
            cid = int(rng.integers(c_lo, c_hi))
            g2op.set_id(cid)
            obs = g2op.reset()
            if float(obs.rho.max()) >= rho_trigger:
                return extract_flat_obs(obs), raw_steps
            done = False
            while (not done) and float(obs.rho.max()) < rho_trigger:
                obs, _, done, _ = g2op.step(do_nothing)
                raw_steps += 1
            if not done:
                return extract_flat_obs(obs), raw_steps

    try:
        while True:
            cmd, payload = conn.recv()
            if cmd == "reset":
                obs_vec, raw_s = _reset_until_risky()
                conn.send((obs_vec, raw_s, env.num_actions))
            elif cmd == "step":
                aid = int(payload)
                obs, r, done, _ = g2op.step(actions_list[aid])
                total_r = float(r)
                raw_steps = 1
                h_step = 1
                while (not done) and float(obs.rho.max()) < rho_trigger:
                    obs, r_idle, done, _ = g2op.step(do_nothing)
                    total_r += (gamma**h_step) * float(r_idle)
                    h_step += 1
                    raw_steps += 1
                ep_surv = float(g2op.nb_time_step) / max_ep_steps if done else -1.0
                if done:
                    obs_vec, extra_raw = _reset_until_risky()
                    raw_steps += extra_raw
                else:
                    obs_vec = extract_flat_obs(obs)
                conn.send((obs_vec, total_r, bool(done), raw_steps, ep_surv))
            elif cmd == "close":
                break
    finally:
        env.close()
        conn.close()


class ParallelIdleGridEnvs:
    """Lightweight multiprocessing vector env for RL2Grid PPO training on disjoint chronics."""

    def __init__(
        self,
        n_envs: int,
        env_id: str,
        difficulty: int,
        rho_trigger: float,
        gamma: float,
        chronic_start: int,
        chronic_end: int,
        seed: int,
    ) -> None:
        self.n_envs = n_envs
        ctx = mp.get_context("spawn")
        self._conns = []
        self._procs = []
        for i in range(n_envs):
            parent_c, child_c = ctx.Pipe()
            p = ctx.Process(
                target=_ppo_env_worker,
                args=(child_c, i, env_id, difficulty, rho_trigger, gamma, chronic_start, chronic_end, seed),
                daemon=True,
            )
            p.start()
            child_c.close()
            self._conns.append(parent_c)
            self._procs.append(p)

    def reset(self) -> tuple[np.ndarray, int, int]:
        for c in self._conns:
            c.send(("reset", None))
        obs_list, raw_total, num_actions = [], 0, 0
        for c in self._conns:
            o, rs, na = c.recv()
            obs_list.append(o)
            raw_total += rs
            num_actions = na
        return np.stack(obs_list, axis=0), raw_total, num_actions

    def step(self, actions: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, list[float]]:
        for c, a in zip(self._conns, actions):
            c.send(("step", int(a)))
        obs_list, rew_list, done_list, raw_total, survs = [], [], [], 0, []
        for c in self._conns:
            o, r, d, rs, surv = c.recv()
            obs_list.append(o)
            rew_list.append(r)
            done_list.append(d)
            raw_total += rs
            if surv >= 0.0:
                survs.append(surv)
        return (
            np.stack(obs_list, axis=0),
            np.asarray(rew_list, dtype=np.float32),
            np.asarray(done_list, dtype=np.float32),
            raw_total,
            survs,
        )

    def close(self) -> None:
        for c in self._conns:
            try:
                c.send(("close", None))
            except Exception:
                pass
        for p in self._procs:
            p.join(timeout=5)


def train_ppo_baseline(args: argparse.Namespace) -> dict[str, Any]:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if (torch.cuda.is_available() and not args.cpu) else "cpu")

    envs = ParallelIdleGridEnvs(
        n_envs=args.n_envs,
        env_id=args.env_id,
        difficulty=args.difficulty,
        rho_trigger=args.rho_trigger,
        gamma=args.gamma,
        chronic_start=30,
        chronic_end=1004,
        seed=args.seed,
    )

    try:
        raw_obs, raw_env_steps, num_actions = envs.reset()
        obs_dim = raw_obs.shape[1]
        rms = RunningMeanStd(obs_dim)
        rms.update(raw_obs)

        agent = RL2GridPPOAgent(obs_dim=obs_dim, num_actions=num_actions).to(device)
        n_params = sum(p.numel() for p in agent.parameters())
        print(
            f"[RL2Grid-PPO] obs_dim={obs_dim} | actions={num_actions} | params={n_params:,} "
            f"| n_envs={args.n_envs} | total_decisions={args.total_decisions:,} | device={device}"
        )

        optimizer = torch.optim.Adam(
            [
                {"params": agent.actor.parameters(), "lr": args.actor_lr, "eps": 1e-5},
                {"params": agent.critic.parameters(), "lr": args.critic_lr, "eps": 1e-5},
            ]
        )

        n_steps = args.n_steps
        batch_size = n_steps * args.n_envs
        minibatch_size = batch_size // args.n_minibatches
        n_updates = max(1, args.total_decisions // batch_size)

        obs_buf = torch.zeros((n_steps, args.n_envs, obs_dim), device=device)
        act_buf = torch.zeros((n_steps, args.n_envs), dtype=torch.long, device=device)
        logp_buf = torch.zeros((n_steps, args.n_envs), device=device)
        rew_buf = torch.zeros((n_steps, args.n_envs), device=device)
        done_buf = torch.zeros((n_steps, args.n_envs), device=device)
        val_buf = torch.zeros((n_steps, args.n_envs), device=device)

        next_obs = torch.as_tensor(rms.normalize(raw_obs), device=device)
        next_done = torch.zeros(args.n_envs, device=device)

        global_decisions = 0
        recent_survs: list[float] = []
        t0 = time.perf_counter()

        for upd in range(1, n_updates + 1):
            frac = 1.0 - float(upd - 1) / float(max(n_updates, 1))
            optimizer.param_groups[0]["lr"] = frac * args.actor_lr
            optimizer.param_groups[1]["lr"] = frac * args.critic_lr

            for step in range(n_steps):
                global_decisions += args.n_envs
                obs_buf[step] = next_obs
                done_buf[step] = next_done

                with torch.no_grad():
                    act, logp, _, val = agent.get_action_and_value(next_obs)
                act_buf[step] = act
                logp_buf[step] = logp
                val_buf[step] = val

                raw_obs, rewards, dones, r_steps, survs = envs.step(act.cpu().numpy())
                raw_env_steps += r_steps
                recent_survs.extend(survs)
                rms.update(raw_obs)

                rew_buf[step] = torch.as_tensor(rewards, device=device)
                next_obs = torch.as_tensor(rms.normalize(raw_obs), device=device)
                next_done = torch.as_tensor(dones, device=device)

            # GAE advantage estimation
            with torch.no_grad():
                next_val = agent.get_value(next_obs)
                advantages = torch.zeros_like(rew_buf)
                last_gae = torch.zeros(args.n_envs, device=device)
                for t in reversed(range(n_steps)):
                    if t == n_steps - 1:
                        next_nonterminal = 1.0 - next_done
                        next_values = next_val
                    else:
                        next_nonterminal = 1.0 - done_buf[t + 1]
                        next_values = val_buf[t + 1]
                    delta = rew_buf[t] + args.gamma * next_values * next_nonterminal - val_buf[t]
                    last_gae = delta + args.gamma * args.gae_lambda * next_nonterminal * last_gae
                    advantages[t] = last_gae
                returns = advantages + val_buf

            b_obs = obs_buf.reshape(-1, obs_dim)
            b_act = act_buf.reshape(-1)
            b_logp = logp_buf.reshape(-1)
            b_adv = advantages.reshape(-1)
            b_ret = returns.reshape(-1)

            inds = np.arange(batch_size)
            for _ in range(args.update_epochs):
                np.random.shuffle(inds)
                for start in range(0, batch_size, minibatch_size):
                    mb = inds[start : start + minibatch_size]
                    _, new_logp, entropy, new_val = agent.get_action_and_value(b_obs[mb], b_act[mb])
                    ratio = (new_logp - b_logp[mb]).exp()

                    mb_adv = b_adv[mb]
                    mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)

                    pg_loss1 = -mb_adv * ratio
                    pg_loss2 = -mb_adv * torch.clamp(ratio, 1.0 - args.clip_coef, 1.0 + args.clip_coef)
                    pg_loss = torch.max(pg_loss1, pg_loss2).mean()
                    v_loss = 0.5 * ((new_val - b_ret[mb]) ** 2).mean()
                    ent_loss = entropy.mean()
                    loss = pg_loss + args.vf_coef * v_loss - args.entropy_coef * ent_loss

                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(agent.parameters(), args.max_grad_norm)
                    optimizer.step()

            if upd % args.log_every == 0 or upd == n_updates:
                dt = time.perf_counter() - t0
                mean_surv = 100.0 * float(np.mean(recent_survs[-50:])) if recent_survs else 0.0
                print(
                    f"[PPO upd {upd:3d}/{n_updates} | {dt:5.1f}s] "
                    f"decisions={global_decisions:,} | raw_grid_steps={raw_env_steps:,} "
                    f"| train_surv(last50)={mean_surv:5.1f}% | pg={pg_loss.item():.3f} "
                    f"vf={v_loss.item():.2f} ent={ent_loss.item():.2f}"
                )

        save_path = Path(args.save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "agent_state_dict": agent.state_dict(),
                "obs_dim": obs_dim,
                "num_actions": num_actions,
                "rms_mean": rms.mean,
                "rms_var": rms.var,
                "env_id": args.env_id,
                "difficulty": args.difficulty,
                "rho_trigger": args.rho_trigger,
                "global_decisions": global_decisions,
                "raw_env_steps": raw_env_steps,
            },
            save_path,
        )
        print(f"[done] Saved RL2Grid-PPO baseline checkpoint to {save_path} ({raw_env_steps:,} total grid steps)")
        return {"checkpoint": str(save_path), "raw_env_steps": raw_env_steps}
    finally:
        envs.close()


def load_ppo_baseline(
    ckpt_path: str,
    device: torch.device | str = "cuda",
) -> tuple[RL2GridPPOAgent, RunningMeanStd, dict[str, Any]]:
    payload = torch.load(ckpt_path, map_location=device, weights_only=False)
    agent = RL2GridPPOAgent(
        obs_dim=int(payload["obs_dim"]),
        num_actions=int(payload["num_actions"]),
    ).to(device)
    agent.load_state_dict(payload["agent_state_dict"])
    agent.eval()
    rms = RunningMeanStd(int(payload["obs_dim"]))
    rms.mean = np.asarray(payload["rms_mean"], dtype=np.float64)
    rms.var = np.asarray(payload["rms_var"], dtype=np.float64)
    return agent, rms, payload


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train fair leak-free RL2Grid-PPO baseline on chronics 30..1003")
    p.add_argument("--env-id", type=str, default="bus14")
    p.add_argument("--difficulty", type=int, default=0)
    p.add_argument("--save-path", type=str, default="checkpoint/rl2grid_ppo_bus14_d0.pt")
    p.add_argument("--n-envs", type=int, default=8)
    p.add_argument("--n-steps", type=int, default=256)
    p.add_argument("--total-decisions", type=int, default=100_000)
    p.add_argument("--rho-trigger", type=float, default=0.85)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--actor-lr", type=float, default=3e-4)
    p.add_argument("--critic-lr", type=float, default=1e-3)
    p.add_argument("--update-epochs", type=int, default=10)
    p.add_argument("--n-minibatches", type=int, default=4)
    p.add_argument("--clip-coef", type=float, default=0.2)
    p.add_argument("--vf-coef", type=float, default=0.5)
    p.add_argument("--entropy-coef", type=float, default=0.01)
    p.add_argument("--max-grad-norm", type=float, default=0.5)
    p.add_argument("--log-every", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--cpu", action="store_true")
    return p


if __name__ == "__main__":
    train_ppo_baseline(build_arg_parser().parse_args())
