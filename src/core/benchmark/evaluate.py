from .agents import Agent, timed_act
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

    