import numpy as np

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

