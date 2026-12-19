"""Switch the hidden source environment every 120 global steps without notifying the router."""
import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from scripts.task_roots import load_task
from src.skills.registry import NodeRegistry
from src.skills.state import build_state_view
from src.task_detection.routing import load_router
from src.task_detection.streaming import StreamingTaskRouter


def evaluate(checkpoint, output, episodes=100):
    names = torch.load(checkpoint, weights_only=True)["task_names"]
    registry = NodeRegistry("runs/v2")
    envs = {}

    def root_for_name(name):
        node, env, _, _ = load_task(name, registry)
        envs[name] = env
        return node

    router = load_router(checkpoint, root_for_name)
    stream = StreamingTaskRouter(router)
    seeds = json.loads(Path("runs/v2/development_plan_seeds.json").read_text())["gru_stream"]["seeds"][:episodes]
    records, global_step = [], 0
    try:
        for seed in seeds:
            for truth, name in enumerate(names):
                env = envs[name]
                obs, _ = env.reset(seed=seed)
                predictions = []
                source_ended = False
                active_env_steps = 0
                # truth is used only in the evaluator's scoring code.
                for offset in range(120):
                    state = replace(build_state_view(env, global_step), step_count=global_step)
                    action = stream.step(obs, state)
                    predictions.append(stream.task_id)
                    reward = 0.0
                    if not source_ended:
                        obs, reward, terminated, truncated, _ = env.step(action)
                        source_ended = terminated or truncated
                        active_env_steps += 1
                    stream.observe_reward(reward)
                    global_step += 1
                    # Hold a terminal scene until the scheduled hidden source switch.
                correct = [i for i, prediction in enumerate(predictions) if prediction == truth]
                latency = correct[0] if correct else 120
                records.append(dict(seed=seed, task=name, latency=latency,
                                    active_env_steps=active_env_steps,
                                    stable_accuracy=sum(p == truth for p in predictions[40:])/80,
                                    predictions=predictions))
    finally:
        for env in envs.values():
            env.close()
    accuracy = float(np.mean([r["stable_accuracy"] for r in records]))
    p95 = float(np.percentile([r["latency"] for r in records], 95))
    report = dict(checkpoint=str(checkpoint), segment_steps=120, records=records, events=stream.events,
                  stream_policy_version=2,
                  terminal_source_policy="hold the final observation and state until the scheduled switch",
                  stable_accuracy=accuracy, p95_latency=p95, accepted=accuracy >= 0.9 and p95 <= 40)
    output.write_text(json.dumps(report, indent=2))
    print(accuracy, p95, flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=100)
    args = parser.parse_args()
    torch.set_num_threads(1)
    evaluate(args.checkpoint, args.output, args.episodes)
