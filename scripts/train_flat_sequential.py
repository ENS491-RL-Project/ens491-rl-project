"""
W4(b): one flat PPO fine-tuned through the curriculum (Unlock -> DoorKey ->
UnlockPickup -> BlockedUnlockPickup), then scored on all four tasks after every
stage. The other side of C1: does a single network forget what it learned?

Each stage starts a fresh PPO (fresh optimizer) from the previous stage's policy
weights and stops at STABLE or at the stage budget, whichever comes first. The
stage budgets, goals and timeouts are `train_flat_baseline.TASKS`, unchanged.
After each stage the policy is scored deterministically on 100 fixed
development seeds per task (matrix[stage][task]).

Resumable: each finished stage is saved (`stage{k}_{task}.pt` + `.json`); a
rerun continues from the last complete stage. A stage cut off mid-way is
simply redone.

Usage:
    python scripts/train_flat_sequential.py --seed 42
    python scripts/train_flat_sequential.py --seed 42 --smoke --out-dir <scratch>
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from src.envs.subgoal_env import NO_HOOK  # noqa: E402
from src.training.node_trainer import (  # noqa: E402
    PrimitivePolicyAdapter,
    pooled_eval_fn,
    set_torch_threads,
    train_primitive,
)
from train_flat_baseline import TASKS, build_flat_ppo  # noqa: E402

ORDER = ("unlock", "doorkey", "unlockpickup", "blocked")
MATRIX_SEED_BASE = 210_000   # unused elsewhere (docs/plans/2026-12-08_overnight_coord.md)
MATRIX_EPISODES = 100
FORGET_DROP = 0.20           # pre-registered: a fall of >= 0.20 from the score right after learning


def score_all(policy, n_episodes: int) -> dict:
    """The current policy on every task, deterministic, same seeds each time."""
    row = {}
    for task in ORDER:
        node = build_flat_ppo(task)
        node.policy = PrimitivePolicyAdapter(policy)
        env_id = TASKS[task]["env"]
        res = pooled_eval_fn(node, [env_id], NO_HOOK, n_episodes=n_episodes,
                             seed_base=MATRIX_SEED_BASE)()
        row[task] = res.as_dict()
    return row


def forgetting(stages: list[dict]) -> dict:
    """For each task, the score at the end of its own stage and the worst later drop."""
    out = {}
    for i, task in enumerate(ORDER[: len(stages)]):
        own = stages[i]["matrix"][task]["success_rate"]
        later = [s["matrix"][task]["success_rate"] for s in stages[i + 1:]]
        drop = (own - min(later)) if later else None
        out[task] = {"learned_stable": stages[i]["stable"], "score_at_own_stage": own,
                     "later_scores": later, "max_drop": drop,
                     "forgot": (None if drop is None or not stages[i]["stable"]
                                else drop >= FORGET_DROP)}
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--smoke", action="store_true", help="tiny budgets; checks the loop only")
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--result", type=Path, default=None)
    ap.add_argument("--n-envs", type=int, default=8)
    ap.add_argument("--torch-threads", type=int, default=1)
    ap.add_argument("--device", default="cpu", choices=["auto", "cpu", "cuda", "mps"])
    args = ap.parse_args()

    set_torch_threads(args.torch_threads)
    out_dir = args.out_dir or REPO / "runs" / "v2" / "baselines" / f"w4b_s{args.seed}"
    result_path = args.result or (out_dir / "result.json" if args.smoke else
                                  REPO / "runs" / "v2" / f"w4b_sequential_s{args.seed}.json")
    out_dir.mkdir(parents=True, exist_ok=True)
    n_eval_matrix = 10 if args.smoke else MATRIX_EPISODES

    stages: list[dict] = []
    state = None
    for k, task in enumerate(ORDER, start=1):
        done = out_dir / f"stage{k}_{task}.json"
        weights = out_dir / f"stage{k}_{task}.pt"
        if done.exists() and weights.exists():
            prev = json.loads(done.read_text())
            want = 8_000 if args.smoke else TASKS[task]["ppo"][0]
            if prev["seed"] != args.seed or prev["budget"] != want:   # e.g. a smoke dir reused
                raise SystemExit(f"{done}: seed/budget {prev['seed']}/{prev['budget']} "
                                 f"differ from this run's {args.seed}/{want}")
            stages.append(prev)
            state = torch.load(weights, weights_only=True)
            print(f"stage {k} {task}: loaded from {done.name}", flush=True)
            continue

        budget, eval_every = TASKS[task]["ppo"]
        n_envs, n_eval = args.n_envs, 50
        if args.smoke:
            budget, eval_every, n_envs, n_eval = 8_000, 2_000, 4, 10
        node = build_flat_ppo(task)
        print(f"stage {k} {task}: budget={budget:,} eval_every={eval_every:,} "
              f"seed={args.seed} init={'previous stage' if state else 'random'}", flush=True)
        report, model = train_primitive(
            node, [TASKS[task]["env"]], NO_HOOK, total_timesteps=budget, eval_every=eval_every,
            n_eval=n_eval, n_envs=n_envs, seed=args.seed, device=args.device,
            init_policy_state=state, verbose=0,
        )
        t0 = time.perf_counter()
        matrix = score_all(model.policy, n_eval_matrix)
        stage = {"stage": k, "task": task, "seed": args.seed, "budget": budget,
                 "steps_trained": report["steps_trained"], "stable": report["stable"],
                 "physical_training_env_steps": report["physical_training_env_steps"],
                 "evaluation_env_steps": report["evaluation_env_steps"],
                 "policy_updates": report["policy_updates"], "wall_seconds": report["wall_seconds"],
                 "init_from_policy_state": report["init_from_policy_state"],
                 "run_id": report.get("run_id"),   # run_dir is an absolute path: not machine-neutral
                 "criterion": report["criterion"], "matrix": matrix,
                 "matrix_seed_base": MATRIX_SEED_BASE, "matrix_episodes": n_eval_matrix,
                 "matrix_wall_seconds": round(time.perf_counter() - t0, 1)}
        state = {k_: v.detach().cpu().clone() for k_, v in model.policy.state_dict().items()}
        torch.save(state, weights)
        done.write_text(json.dumps(stage, indent=2))
        stages.append(stage)
        print(f"stage {k} {task}: stable={stage['stable']} steps={stage['steps_trained']:,} "
              f"matrix={ {t: m['success_rate'] for t, m in matrix.items()} }", flush=True)

    result = {"seed": args.seed, "order": list(ORDER), "smoke": args.smoke,
              "stages": stages, "forgetting": forgetting(stages),
              "forget_drop_threshold": FORGET_DROP}
    result_path.write_text(json.dumps(result, indent=2))
    print(f"wrote {result_path}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
