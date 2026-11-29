"""Compare a trained GRU with supplied task identities on identical seeded episodes."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from scripts.collect_gru_ppo_rollouts import RUNS, load_policy
from scripts.task_roots import load_task
from src.skills.registry import NodeRegistry
from src.task_detection.routing import TaskRouter, load_router


class KnownTask:
    def __init__(self, task_id, num_tasks):
        self.task_id = task_id
        self.num_tasks = num_tasks

    def __call__(self, observations):
        return SimpleNamespace(task_id=self.task_id, confidence=1.0)


def evaluate(checkpoint, seed_base, episodes):
    names = torch.load(checkpoint, map_location="cpu", weights_only=True)["task_names"]
    registry = NodeRegistry(RUNS)

    def root_for_name(name):
        node, env, _, _ = load_task(name, registry)
        env.close()
        return node

    router = load_router(checkpoint, root_for_name)
    confusion = [[0] * (len(names) + 1) for _ in names]
    rows = []
    for task_id, name in enumerate(names):
        _, env, _, _ = load_task(name, registry)
        goal = router.roots[task_id].goal
        oracle = TaskRouter(KnownTask(task_id, len(names)), router.roots, 1)
        results = []
        try:
            for seed in range(seed_base, seed_base + episodes):
                direct = oracle.run_episode(env, seed, task_goal=goal)
                routed = router.run_episode(env, seed, task_goal=goal)
                prediction = routed["predicted_task"]
                confusion[task_id][prediction if prediction >= 0 else len(names)] += 1
                results.append({"seed": seed, "oracle_success": direct["task_success"],
                                **{k: v for k, v in routed.items() if k != "trace"}})
        finally:
            env.close()
        latency = [r["recognition_steps"] for r in results if r["recognition_steps"] is not None]
        oracle_rate = float(np.mean([r["oracle_success"] for r in results]))
        routed_rate = float(np.mean([r["task_success"] for r in results]))
        rows.append(dict(task=name, oracle_success_rate=oracle_rate,
                         routed_success_rate=routed_rate, success_gap=oracle_rate-routed_rate,
                         unknown_rate=sum(r["predicted_task"] < 0 for r in results)/episodes,
                         mean_recognition_steps=float(np.mean(latency)) if latency else None,
                         episodes=results))
    return dict(checkpoint=str(checkpoint), seed_base=seed_base, episodes_per_task=episodes,
                labels=names + ["unknown"], confusion_matrix=confusion, tasks=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--seed-base", type=int, default=94000)
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("episodes must be positive")
    torch.set_num_threads(1)
    with torch.inference_mode():
        report = evaluate(args.checkpoint, args.seed_base, args.episodes)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2))
    for row in report["tasks"]:
        print(row["task"], row["oracle_success_rate"], row["routed_success_rate"], row["unknown_rate"])


if __name__ == "__main__":
    main()
