"""Compare a trained GRU with supplied task identities on identical seeded episodes."""
import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from scripts.collect_gru_ppo_rollouts import RUNS
from scripts.task_roots import load_task
from src.skills.registry import NodeRegistry
from src.training.run_store import policy_hash
from src.task_detection.routing import TaskRouter, load_router


class KnownTask:
    def __init__(self, task_id, num_tasks):
        self.task_id = task_id
        self.num_tasks = num_tasks

    def __call__(self, observations):
        return SimpleNamespace(task_id=self.task_id, confidence=1.0)


def evaluate(checkpoint, seed_base, episodes, env_factory_for_task=None):
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    names = saved["task_names"]
    registry = NodeRegistry(RUNS)

    def root_for_name(name):
        node, env, _, _ = load_task(name, registry)
        env.close()
        return node

    router = load_router(checkpoint, root_for_name)
    confusion = [[0] * (len(names) + 1) for _ in names]
    rows = []
    for task_id, name in enumerate(names):
        if env_factory_for_task is None:
            _, env, _, _ = load_task(name, registry)
        else:
            env = env_factory_for_task(name)
        goal = router.roots[task_id].goal
        oracle = TaskRouter(KnownTask(task_id, len(names)), router.roots, 1)
        results = []
        try:
            for seed in range(seed_base, seed_base + episodes):
                direct = oracle.run_episode(env, seed, task_goal=goal)
                routed = router.run_episode(env, seed, task_goal=goal)
                delayed = None
                if routed["recognition_steps"] is not None:
                    matched = TaskRouter(KnownTask(task_id, len(names)), router.roots, 1,
                                         min_observations=routed["recognition_steps"] + 1,
                                         recognition_root=router.recognition_root)
                    delayed = matched.run_episode(env, seed, task_goal=goal)["task_success"]
                prediction = routed["predicted_task"]
                confusion[task_id][prediction if prediction >= 0 else len(names)] += 1
                results.append({"seed": seed, "oracle_success": direct["task_success"],
                                "oracle_after_same_wait_success": delayed,
                                **{k: v for k, v in routed.items() if k != "trace"}})
        finally:
            env.close()
        latency = [r["recognition_steps"] for r in results if r["recognition_steps"] is not None]
        oracle_rate = float(np.mean([r["oracle_success"] for r in results]))
        routed_rate = float(np.mean([r["task_success"] for r in results]))
        observer_successes = [r for r in results if r["observer_goal_reached"] is True]
        rows.append(dict(task=name, oracle_success_rate=oracle_rate,
                         classification_accuracy=sum(r["predicted_task"] == task_id for r in results)/episodes,
                         task_solved_by_observer_rate=sum(r["task_reached_before_selection"] is True
                                                         for r in results)/episodes,
                         observer_success_rate=(len(observer_successes)/episodes
                                                if router.recognition_root is not None else None),
                         classification_accuracy_given_observer_success=(
                             sum(r["predicted_task"] == task_id for r in observer_successes)/len(observer_successes)
                             if observer_successes else None),
                         routed_success_rate=routed_rate, success_gap=oracle_rate-routed_rate,
                         unknown_rate=sum(r["predicted_task"] < 0 for r in results)/episodes,
                         mean_recognition_steps=float(np.mean(latency)) if latency else None,
                         episodes=results))
    return dict(checkpoint=str(checkpoint), checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                seed_base=seed_base, episodes_per_task=episodes,
                routing=saved.get("routing", {}),
                roots={names[i]: {"id": n.id, "spec_hash": n.spec_hash(),
                                  "policy_sha256": policy_hash(n.policy)} for i, n in router.roots.items()},
                labels=names + ["unknown"], confusion_matrix=confusion, tasks=rows)


def evaluate_interleaved(checkpoint, seed_base, episodes):
    """Measure task changes at episode boundaries using one persistent router instance."""
    names = torch.load(checkpoint, map_location="cpu", weights_only=True)["task_names"]
    registry = NodeRegistry(RUNS)
    environments = {}

    def load_root(name):
        node, env, _, _ = load_task(name, registry)
        environments[name] = env
        return node

    router = load_router(checkpoint, load_root)
    records = {name: [] for name in names}
    previous = None
    try:
        for seed in range(seed_base, seed_base + episodes):
            for task_id, name in enumerate(names):
                result = router.run_episode(environments[name], seed, task_goal=router.roots[task_id].goal)
                records[name].append(dict(seed=seed, previous_task=previous,
                                          **{k: v for k, v in result.items() if k != "trace"}))
                previous = name
    finally:
        for env in environments.values():
            env.close()
    rows = []
    for task_id, name in enumerate(names):
        results = records[name]
        latency = [r["recognition_steps"] for r in results if r["recognition_steps"] is not None]
        rows.append(dict(task=name,
                         classification_accuracy=sum(r["predicted_task"] == task_id for r in results)/episodes,
                         routed_success_rate=sum(r["task_success"] for r in results)/episodes,
                         unknown_rate=sum(r["predicted_task"] < 0 for r in results)/episodes,
                         mean_recognition_steps=float(np.mean(latency)) if latency else None,
                         episodes=results))
    return dict(checkpoint=str(checkpoint), seed_base=seed_base, episodes_per_task=episodes,
                switching_protocol="reset environment and clear observation window between episode tasks",
                task_order=names, tasks=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--seed-base", type=int, default=94000)
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--interleaved", action="store_true", help="Alternate tasks at episode boundaries")
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("episodes must be positive")
    torch.set_num_threads(1)
    with torch.inference_mode():
        evaluator = evaluate_interleaved if args.interleaved else evaluate
        report = evaluator(args.checkpoint, args.seed_base, args.episodes)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2))
    for row in report["tasks"]:
        print(row["task"], row.get("oracle_success_rate"), row["routed_success_rate"], row["unknown_rate"])


if __name__ == "__main__":
    main()
