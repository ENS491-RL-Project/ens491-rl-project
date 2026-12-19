"""
0017 option 1, stage 1 rows: get_key_b after each pilot move_blocker's handoff, plus retention on Unlock.

Plan: docs/plans/2026-11-29_get_key_b_plan.md. Evaluation only. Output: runs/v2/get_key_b_rows.json.

    python scripts/eval_get_key_b.py --smoke
    python scripts/eval_get_key_b.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from src.envs.subgoal_env import NO_HOOK  # noqa: E402
from src.skills.registry import NodeRegistry  # noqa: E402
from src.training.evaluation import heldout_seeds  # noqa: E402
from src.training.node_trainer import attach_sb3_primitive_policy, pooled_eval_fn, set_torch_threads  # noqa: E402
from eval_a5_handoff import SEEDS, load_pilot  # noqa: E402
from eval_a5_transfer import row  # noqa: E402
from h7_nodes import BLOCKED, RUNS, load_unlock_pickup  # noqa: E402
from train_get_key_b import build_get_key_b  # noqa: E402
from train_primitives import UNLOCK, specs  # noqa: E402

SEED_BASE, N = 83000, 500


def load_get_key_b(seed):
    node, spec = build_get_key_b()
    attach_sb3_primitive_policy(node, BLOCKED, spec["hook"])
    report = json.loads((RUNS / f"get_key_b_pilot_s{seed}.json").read_text())
    state = torch.load(REPO / "runs" / "training" / report["run_id"] / "policy_state_dict.pt",
                       map_location="cpu", weights_only=True)
    node.policy.load_state_dict(state)
    return node, spec, report


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--torch-threads", type=int, default=2)
    args = ap.parse_args()
    set_torch_threads(args.torch_threads)
    prims, *_ = load_unlock_pickup(NodeRegistry(RUNS), verbose=False)
    open_door = prims["open_door"]
    makers = {m: load_pilot(m, "move_blocker", "move_blocker_pilot")[0] for m in SEEDS}
    seeds = range(SEED_BASE, SEED_BASE + (10 if args.smoke else N))
    out = {"env": BLOCKED, "seeds": [seeds.start, seeds.stop - 1], "mode": "argmax", "get_key_b": {}}
    home_hook = specs()["get_key"]["hook"]

    for gs in SEEDS:
        gk, spec, report = load_get_key_b(gs)
        got = pooled_eval_fn(gk, spec["env_ids"], spec["hook"], n_episodes=50,
                             seed_base=heldout_seeds(1)[0])().successes
        want = report["heldout"]["successes"]
        if got != want:
            raise RuntimeError(f"get_key_b s{gs}: {got}/50 held-out, the run recorded {want}/50")
        block = {"stable": report["stable"], "steps": report["steps_trained"], "heldout": want}
        home = pooled_eval_fn(gk, [UNLOCK], home_hook, n_episodes=50, seed_base=heldout_seeds(1)[0])()
        block["G3_unlock"] = {"successes": home.successes, "n": 50, "success_rate": round(home.success_rate, 4)}
        print(f"\nget_key_b seed {gs}: stable={report['stable']} steps={report['steps_trained']:,} "
              f"held-out {want}/50 (reproduced); G3 Unlock {home.successes}/50", flush=True)
        for m, mb in makers.items():
            g1 = row(gk, (mb,), NO_HOOK, seeds)
            g2 = row(open_door, (mb, gk), NO_HOOK, seeds)
            for r in (g1, g2):
                r["unconditional_rate"] = round(r["successes"] / r["episodes"], 4)
            block[f"maker_{m}"] = {"G1": g1, "G2": g2}
            print(f"  handoff maker {m}: G1 {g1['successes']}/{g1['prefix_successes']} cond {g1['success_rate']} "
                  f"uncond {g1['unconditional_rate']} {g1['failures']}  |  G2 {g2['successes']}/{g2['prefix_successes']} "
                  f"cond {g2['success_rate']}", flush=True)
        out["get_key_b"][gs] = block
    if not args.smoke:
        path = RUNS / "get_key_b_rows.json"
        path.write_text(json.dumps(out, indent=1), encoding="utf-8")
        print(f"\nwrote {path.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
