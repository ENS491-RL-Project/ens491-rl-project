"""W4(b) collapse probe: UnlockPickup stage from stage-2 weights, two learning rates.
Plan: docs/plans/2026-12-08_W4b_collapse_probe_plan.md.
Usage: python scripts/probe_w4b_collapse.py --seed 42 --lr 3e-5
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
from src.training.node_trainer import set_torch_threads, train_primitive  # noqa: E402
from train_flat_baseline import TASKS, build_flat_ppo  # noqa: E402
from train_flat_sequential import MATRIX_EPISODES, score_all  # noqa: E402

BUDGET = 1_000_000


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True, help="W4(b) seed whose stage-2 weights start the run")
    ap.add_argument("--lr", type=float, required=True)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    set_torch_threads(1)

    src = REPO / "runs" / "v2" / "baselines" / f"w4b_s{args.seed}"
    state = torch.load(src / "stage2_doorkey.pt", weights_only=True)
    before = json.loads((src / "stage2_doorkey.json").read_text())["matrix"]
    out_dir = REPO / "runs" / "v2" / "baselines" / "w4b_probe"
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"s{args.seed}_lr{args.lr:g}" + ("_smoke" if args.smoke else "")
    budget, eval_every, n_envs, n_eval, n_matrix = ((8_000, 2_000, 4, 10, 10) if args.smoke
                                                    else (BUDGET, TASKS["unlockpickup"]["ppo"][1], 8, 50, MATRIX_EPISODES))
    node = build_flat_ppo("unlockpickup")
    report, model = train_primitive(
        node, [TASKS["unlockpickup"]["env"]], NO_HOOK, total_timesteps=budget, eval_every=eval_every,
        n_eval=n_eval, n_envs=n_envs, seed=args.seed + 100, device="cpu",
        ppo_overrides={"learning_rate": args.lr}, init_policy_state=state, verbose=0)
    after = score_all(model.policy, n_matrix)
    res = {"start_seed": args.seed, "train_seed": args.seed + 100, "learning_rate": args.lr, "budget": budget,
           "stable": report["stable"], "steps_trained": report["steps_trained"],
           "stage2_matrix": {t: m["success_rate"] for t, m in before.items()},
           "after_matrix": {t: m["success_rate"] for t, m in after.items()}, "smoke": args.smoke}
    (out_dir / f"{tag}.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
