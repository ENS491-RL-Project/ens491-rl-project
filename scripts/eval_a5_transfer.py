"""
A5 transfer probe: the frozen Unlock skills on BlockedUnlockPickup with the ball moved (oracle
`move_blocker`) and, on the same layouts, with the ball removed.

Plan (rows, seeds, predictions, readings): docs/plans/2026-11-29_A5_transfer_probe_plan.md.
Evaluation only. Output: runs/v2/a5_transfer_probe.json.

    python scripts/eval_a5_transfer.py --smoke     10 seeds per row, nothing written
    python scripts/eval_a5_transfer.py
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from src.envs.subgoal_env import clear_blocker, compose, relocate_blocker  # noqa: E402
from src.skills.executor import Executor  # noqa: E402
from src.skills.registry import NodeRegistry  # noqa: E402
from src.skills.state import build_state_view  # noqa: E402
from src.training.evaluation import heldout_seeds, wilson_lower, wilson_upper  # noqa: E402
from src.training.node_trainer import execution_env_factory, set_torch_threads  # noqa: E402
from diagnose_pickup_box import _full_state  # noqa: E402
from h7_nodes import BLOCKED, UNLOCKPICKUP, load_unlock_pickup  # noqa: E402
from observe_system import _InvocationCycle, run_row  # noqa: E402  (one classifier for both scripts)
from train_primitives import UNLOCK  # noqa: E402

RUNS = REPO / "runs" / "v2"
SEED_BASE, N = 81000, 500
VARIANTS = {
    "moved": relocate_blocker(),
    # Same hook first, so the layout and the env's RNG draws are identical; then the ball goes.
    "removed": compose(relocate_blocker(), clear_blocker()),
}


def run_node(node, env, obs, version):
    """Run one node to its own termination from the current state; label a failure as observe_system does."""
    u = env.unwrapped
    sv = build_state_view(env, version)
    ex = Executor(node)
    state, acting, ended, steps = _full_state(u), None, False, 0
    cycle = _InvocationCycle()
    while steps < node.timeout:
        action = ex.act(obs, sv)
        if action is None:
            break
        frame = ex.stack[-1]
        acting, before = frame.node.id, state
        obs, _, terminated, truncated, _ = env.step(action)
        steps += 1
        version += 1
        sv = build_state_view(env, version)
        ex.observe_reward(0.0)
        state = _full_state(u)
        cycle.observe(frame, before, state)
        if terminated or truncated:
            ended = True
            break
    success = bool(node.goal(sv))
    label = None
    if not success:
        loop = cycle.evidence(sv)
        label = ("env_ended" if ended and steps < node.timeout
                 else f"loop:{loop['node']}" if loop else f"timeout:{acting}")
    return obs, version, {"success": success, "steps": steps, "label": label, "ended": ended}


def episode(node, prefix, env, seed):
    obs, _ = env.reset(seed=seed)
    version = 0
    for p in prefix:
        obs, version, r = run_node(p, env, obs, version)
        if not r["success"] or r["ended"]:
            return {"seed": seed, "prefix_ok": False, "prefix_failed": p.id}
    _, _, r = run_node(node, env, obs, version)
    return {"seed": seed, "prefix_ok": True, **r}


def row(node, prefix, hook, seeds, env_id=BLOCKED):
    env = execution_env_factory(env_id, hook)()
    try:
        eps = [episode(node, prefix, env, s) for s in seeds]
    finally:
        env.close()
    scored = [e for e in eps if e["prefix_ok"]]
    ok = [e for e in scored if e["success"]]
    bad = [e for e in scored if not e["success"]]
    labels = Counter(e["label"] for e in bad)
    n = len(scored)
    return {
        "node": node.id, "prefix": [p.id for p in prefix], "hook": hook.spec,
        "episodes": len(eps), "prefix_successes": n, "successes": len(ok),
        "success_rate": round(len(ok) / n, 4) if n else None,
        "wilson": [round(wilson_lower(len(ok), n), 4), round(wilson_upper(len(ok), n), 4)] if n else None,
        "steps_on_success": {"mean": round(statistics.mean(e["steps"] for e in ok), 1),
                             "median": statistics.median(e["steps"] for e in ok)} if ok else None,
        "failures": dict(labels.most_common()),
        "example_seeds": {k: [e["seed"] for e in bad if e["label"] == k][:5] for k in labels},
        "prefix_failures": dict(Counter(e["prefix_failed"] for e in eps if not e["prefix_ok"])),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--torch-threads", type=int, default=2)
    args = ap.parse_args()
    set_torch_threads(args.torch_threads)

    prims, unlock_door, drop_held, pickup_box, unlock_pickup = load_unlock_pickup(NodeRegistry(RUNS), verbose=False)
    get_key, open_door = prims["get_key"], prims["open_door"]

    # Self-check: the loading path must reproduce the regression sweep on the held-out seeds.
    recorded = {r["node"]: r["successes"] for r in
                json.loads((RUNS / "regression.json").read_text(encoding="utf-8"))["rows"]}
    for node, env_id in ((unlock_door, UNLOCK), (unlock_pickup, UNLOCKPICKUP)):
        got = run_row(node, execution_env_factory(env_id), heldout_seeds(50))["successes"]
        if got != recorded[node.id]:
            raise RuntimeError(f"{node.id}: {got}/50 on the held-out seeds, regression.json has {recorded[node.id]}")
    print("self-check: unlock_door and unlock_pickup reproduce regression.json on the held-out seeds")

    rows = {   # name: (node, prefix)
        "R1": (get_key, ()),
        "R2": (open_door, (get_key,)),
        "R3": (unlock_door, ()),
        "R4": (drop_held, (unlock_door,)),
        "R5": (pickup_box, (unlock_door, drop_held)),
        "R6": (unlock_pickup, ()),
    }
    seeds = range(SEED_BASE, SEED_BASE + (10 if args.smoke else N))
    out = {"env": BLOCKED, "seeds": [seeds.start, seeds.stop - 1], "mode": "argmax", "rows": {}}
    for name, (node, prefix) in rows.items():
        out["rows"][name] = {}
        for variant, hook in VARIANTS.items():
            r = row(node, prefix, hook, seeds)
            out["rows"][name][variant] = r
            s = r["steps_on_success"]
            print(f"{name} {node.id:<22} {variant:<8} {r['successes']:>3}/{r['prefix_successes']:<3} "
                  f"{r['wilson']}  steps {s['mean'] if s else '-':>6}  {r['failures']}  "
                  f"prefix {r['prefix_failures']}", flush=True)
        m, d = (out["rows"][name][v]["success_rate"] for v in ("moved", "removed"))
        out["rows"][name]["ball_effect"] = round(d - m, 4) if None not in (m, d) else None

    if not args.smoke:
        path = RUNS / "a5_transfer_probe.json"
        path.write_text(json.dumps(out, indent=1), encoding="utf-8")
        print(f"\nwrote {path.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
