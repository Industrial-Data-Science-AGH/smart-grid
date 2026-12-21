from .agents import Agent, timed_act
from .config import BenchmarkConfig
from .env import make_env

from collections.abc import Callable

import numpy as np

RISK_THRESHOLD = 0.95

def run_episode(
    env,
    agent: Agent,
    scenario: str,
    env_seed: int,
) -> dict:
    
    env.set_id(scenario)
    env.seed(env_seed)

    obs = env.reset()
    reset = getattr(agent, "reset", None)

    if callable(reset):
        reset(obs)

    done = False
    max_steps = env.max_episode_duration()
    do_nothing = env.action_space({})
    steps = 0
    risk_steps = 0
    actions_taken = 0
    illegal_actions = 0
    total_decision_ms = 0.0
    while not done:
        if obs.rho.max() >= RISK_THRESHOLD:
            risk_steps += 1

        action, decision_ms = timed_act(agent, obs)

        if action != do_nothing:
            actions_taken += 1
        total_decision_ms += decision_ms

        obs, _, done, info = env.step(action)
        steps += 1

        if info["is_illegal"]:
            illegal_actions += 1

    return {
        "scenario": scenario,
        "env_seed": env_seed,
        "steps_survived": steps,
        "max_steps": max_steps,
        "survival": steps/max_steps,
        "risk_steps": risk_steps,
        "actions_taken": actions_taken,
        "illegal_actions": illegal_actions,
        "mean_decision_ms": total_decision_ms / steps
    }

def evaluate(make_agent: Callable[[object], Agent], config: BenchmarkConfig) -> list[dict]:
    results = []

    with make_env("test", config) as env:
        agent = make_agent(env)

        for scenario in config.test_scenarios:
            for env_seed in config.env_seeds:
                results.append(run_episode(env, agent, scenario, env_seed))

    return results

def summarize(results: list[dict]) -> dict:
    if not results:
        raise ValueError("Cannot summarize empty results")

    steps = [r["steps_survived"] for r in results]
    survival = [r["survival"] for r in results]
    decision_ms = [r["mean_decision_ms"] for r in results]

    total_steps = sum(steps)
    total_risk = sum(r["risk_steps"] for r in results)
    total_actions = sum(r["actions_taken"] for r in results)
    total_illegal = sum(r["illegal_actions"] for r in results)

    if total_steps == 0:
        raise ValueError("Cannot summarize episodes with zero total steps")

    return {
        "episodes": len(results),
        "mean_survival": float(np.mean(survival)),
        "std_survival": float(np.std(survival)),
        "mean_steps_survived": total_steps / len(results),
        "total_risk_steps": total_risk,
        "risk_rate": total_risk / total_steps,
        "total_actions_taken": total_actions,
        "action_rate": total_actions / total_steps,
        "total_illegal_actions": total_illegal,
        "illegal_action_rate": total_illegal / total_actions if total_actions else 0.0,
        "mean_decision_ms": float(np.average(decision_ms, weights=steps)),
    }

