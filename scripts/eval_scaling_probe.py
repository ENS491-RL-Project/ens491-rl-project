"""
Scaling probe (evaluation only): the frozen `solve_doorkey` root, trained on DoorKey 6x6,
run unchanged on bigger DoorKey maps. Deterministic execution, the root supplied (no GRU),
50 development layouts per map (seeds 212000-212049; final test seeds untouched).

For each failure it records which skill was active when the run ended and how it ended
(`root_end`: the root closed itself, by timeout or decision budget, before the env limit;
`env_limit`: the env's own step limit). It does not separate the cause of failure.

Usage (from the repo root):
    python scripts/eval_scaling_probe.py
Writes runs/v2/scaling_probe_doorkey.json
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(REPO), str(REPO / "scripts")]

from scripts.task_roots import load_task  # noqa: E402
from src.skills.executor import Executor  # noqa: E402
from src.skills.registry import NodeRegistry  # noqa: E402
from src.skills.state import build_state_view  # noqa: E402
from src.training.node_trainer import execution_env_factory  # noqa: E402
from train_flat_baseline import TASKS  # noqa: E402

ENVS = ["MiniGrid-DoorKey-6x6-v0", "MiniGrid-DoorKey-8x8-v0", "MiniGrid-DoorKey-16x16-v0"]
SEEDS = range(212000, 212050)


def main() -> int:
    registry = NodeRegistry(REPO / "runs/v2")
    root, tmp, _, _ = load_task("doorkey", registry)
    tmp.close()
    goal = TASKS["doorkey"]["goal"]()
    rows = []
    for env_id in ENVS:
        successes, failures = 0, Counter()
        for seed in SEEDS:
            env = execution_env_factory(env_id)()
            obs, _ = env.reset(seed=seed)
            ex, t, ended, truncated, action, active = Executor(root), 0, False, False, 0, None
            while not ended:
                sv = build_state_view(env, t)
                action = ex.act(obs, sv)
                if action is None:
                    break
                active = ex.stack[-1].node.id
                obs, r, term, truncated, _ = env.step(action)
                t += 1
                ex.observe_reward(r)
                ended = term or truncated
            ok = bool(goal(build_state_view(env, t)))
            successes += ok
            if not ok:
                how = "env_limit" if truncated else "root_end"
                failures[f"{active} | {how}"] += 1
            env.close()
        rows.append({"env_id": env_id, "episodes": len(SEEDS), "successes": successes,
                     "failures_by_active_skill": dict(failures)})
        print(f"{env_id}: {successes}/{len(SEEDS)}  {dict(failures)}", flush=True)
    out = {"root": root.id, "spec_hash": root.spec_hash(), "root_timeout": root.timeout,
           "seeds": [SEEDS.start, SEEDS.stop - 1], "execution": "deterministic, root supplied",
           "rows": rows}
    path = REPO / "runs/v2/scaling_probe_doorkey.json"
    path.write_text(json.dumps(out, indent=2))
    print("wrote", path.relative_to(REPO))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
