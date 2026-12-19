"""
A5 with the learned `move_blocker`: the frozen Unlock skills after the real handoff.

Plan: docs/plans/2026-11-29_A5_learned_handoff_plan.md. Evaluation only.
Output: runs/v2/a5_learned_handoff.json.

    python scripts/eval_a5_handoff.py --smoke
    python scripts/eval_a5_handoff.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from src.envs.subgoal_env import NO_HOOK  # noqa: E402
from src.skills.registry import NodeRegistry  # noqa: E402
from src.training.evaluation import heldout_seeds, wilson_lower, wilson_upper  # noqa: E402
from src.training.node_trainer import (  # noqa: E402
    attach_sb3_primitive_policy,
    execution_env_factory,
    pooled_eval_fn,
    set_torch_threads,
)
from eval_a5_transfer import row, run_node  # noqa: E402
from h7_nodes import BLOCKED, h7_primitive_specs, load_unlock_pickup  # noqa: E402
from train_primitives import build_node  # noqa: E402

RUNS = REPO / "runs" / "v2"
TRAINING = REPO / "runs" / "training"
SEED_BASE, N = 82000, 500
SEEDS = (42, 43, 44)


def load_pilot(seed, name, prefix):
    spec = h7_primitive_specs()[name]
    report = json.loads((RUNS / f"{prefix}_s{seed}.json").read_text())
    run_id = report["run_id"]
    node = build_node(spec)
    attach_sb3_primitive_policy(node, BLOCKED, spec["hook"])
    # The archive holds weights only (no meta.json), so load them directly, as registry.load_into does.
    checkpoint = REPO / report.get("checkpoint_path", TRAINING / run_id / "policy_state_dict.pt")
    if report.get("checkpoint_sha256") and hashlib.sha256(checkpoint.read_bytes()).hexdigest() != report["checkpoint_sha256"]:
        raise ValueError("Reset-maker checkpoint checksum mismatch")
    state = torch.load(checkpoint,
                       map_location="cpu", weights_only=True)
    node.policy.load_state_dict(state)
    return node, spec


def own_hook_split(node, spec, seeds):
    """H6: the training distribution, split by what the hand holds at the start."""
    env = execution_env_factory(BLOCKED, spec["hook"])()
    split = {"key": [], "empty": []}
    try:
        for s in seeds:
            obs, _ = env.reset(seed=s)
            held = "key" if env.unwrapped.carrying is not None else "empty"
            _, _, r = run_node(node, env, obs, 0)
            split[held].append(r)
    finally:
        env.close()
    out = {}
    for k, eps in split.items():
        ok = sum(e["success"] for e in eps)
        out[k] = {"n": len(eps), "successes": ok,
                  "success_rate": round(ok / len(eps), 4) if eps else None,
                  "failures": dict(Counter(e["label"] for e in eps if not e["success"]))}
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--torch-threads", type=int, default=2)
    ap.add_argument("--spec", default="move_blocker", help="key in h7_primitive_specs()")
    ap.add_argument("--prefix", default="move_blocker_pilot", help="runs/v2/<prefix>_s<seed>.json holds the run id")
    ap.add_argument("--out", default="a5_learned_handoff.json")
    args = ap.parse_args()
    set_torch_threads(args.torch_threads)

    prims, unlock_door, drop_held, pickup_box, unlock_pickup = load_unlock_pickup(NodeRegistry(RUNS), verbose=False)
    get_key = prims["get_key"]
    seeds = range(SEED_BASE, SEED_BASE + (10 if args.smoke else N))
    out = {"env": BLOCKED, "seeds": [seeds.start, seeds.stop - 1], "mode": "argmax", "spec": args.spec, "pilots": {}}

    for ps in SEEDS:
        mb, spec = load_pilot(ps, args.spec, args.prefix)
        recorded = json.loads((RUNS / f"{args.prefix}_s{ps}.json").read_text())["heldout"]["successes"]
        got = pooled_eval_fn(mb, spec_env := [BLOCKED], spec["hook"], n_episodes=50,
                             seed_base=heldout_seeds(1)[0])().successes
        if got != recorded:
            raise RuntimeError(f"pilot s{ps}: {got}/50 held-out, the pilot recorded {recorded}/50")
        print(f"\npilot seed {ps}: loaded, reproduces its held-out score ({got}/50)")
        rows = {   # name: (node, prefix)
            "H0": (mb, ()),
            "H1": (get_key, (mb,)),
            "H2": (unlock_door, (mb,)),
            "H3": (drop_held, (mb, unlock_door)),
            "H4": (pickup_box, (mb, unlock_door, drop_held)),
            "H5": (unlock_pickup, (mb,)),
        }
        block = {}
        for name, (node, prefix) in rows.items():
            r = row(node, prefix, NO_HOOK, seeds)
            r["unconditional_rate"] = round(r["successes"] / r["episodes"], 4)
            block[name] = r
            print(f"  {name} {node.id:<22} {r['successes']:>3}/{r['prefix_successes']:<3} cond "
                  f"{r['success_rate']}  uncond {r['unconditional_rate']}  {r['failures']}", flush=True)
        block["H6"] = own_hook_split(mb, spec, seeds)
        print(f"  H6 own hook, by start: {block['H6']}")
        out["pilots"][ps] = block

    if not args.smoke:
        path = RUNS / args.out
        path.write_text(json.dumps(out, indent=1), encoding="utf-8")
        print(f"\nwrote {path.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
