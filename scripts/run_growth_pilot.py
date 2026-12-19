"""Manual lifecycle and growth-order pilot on a pre-DoorKey library snapshot."""
import argparse
import json
from pathlib import Path

import torch

from scripts.collect_gru_ppo_rollouts import load_policy
from src.skills.predicates import door_locked, on_goal_tile
from src.skills.registry import NodeRegistry
from src.training.lifecycle import SkillLifecycle, TaskSpec
from src.training.node_trainer import pooled_eval_fn, execution_env_factory


def run(seed, output):
    output.mkdir(parents=True, exist_ok=True)
    bank = NodeRegistry("runs/v2")
    unlock, env, _, _ = load_policy("unlock_door", bank)
    env.close()
    goal, env, _, _ = load_policy("go_to_goal", bank)
    env.close()
    children = [*unlock.children, goal, unlock]
    task = TaskSpec(task_id="doorkey", name="growth_doorkey", env_ids=("MiniGrid-DoorKey-6x6-v0",),
                    goal=on_goal_tile(), initiation=door_locked(), timeout=360, seed=seed)
    rows = {}
    for strategy in ("composite_first", "primitive_first"):
        lifecycle = SkillLifecycle(NodeRegistry(output / strategy))
        result = lifecycle.run(task, children, strategy)
        row = dict(state=result["state"], record=result["record"], child_set_size=len(children))
        if result["root"] is not None:
            root = result["root"]
            seeds = json.loads(Path("runs/v2/development_plan_seeds.json").read_text())["growth_eval"]["seed_base"]
            row["fresh"] = pooled_eval_fn(root, task.env_ids, task.reset_hook, n_episodes=100, seed_base=seeds,
                                         env_factory_fn=execution_env_factory)().as_dict()
            # Duplicate notification must reuse the already published root.
            repeated = lifecycle.run(task, children, strategy)
            assert repeated["root"].id == root.id
            row["duplicate_reused"] = True
        rows[strategy] = row
        (output / "report.json").write_text(json.dumps(dict(seed=seed, tasks=rows), indent=2))
        print(strategy, row["state"], row.get("fresh"), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    run(args.seed, args.output)
