"""Collect known-task observations using the router's pre-selection rotation policy."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts.collect_gru_ppo_rollouts import RUNS
from scripts.task_roots import TASK_POLICIES, load_task
from src.skills.registry import NodeRegistry
from src.skills.state import build_state_view
from src.task_detection.routing import RecognitionObserver
from src.training.run_store import policy_hash
from src.training.node_trainer import execution_env_factory


def collect(directory, episodes, seed_base, steps, observation_policy="rotate_right", reset_hook=None):
    directory.mkdir(parents=True, exist_ok=True)
    recognition_root = None
    if observation_policy == "common_unlock":
        recognition_root, temporary, _, _ = load_task("unlock", NodeRegistry(RUNS))
        temporary.close()
    for name in TASK_POLICIES:
        _, env, _, env_id = load_task(name, NodeRegistry(RUNS))
        if reset_hook is not None:
            env.close()
            env = execution_env_factory(env_id, reset_hook)()
        observations, lengths, ids, decision_offsets = [], [], [], []
        try:
            for episode in range(episodes):
                obs, _ = env.reset(seed=seed_base + episode)
                trajectory = [obs.copy()]
                observer = RecognitionObserver(recognition_root)
                decision_offset = None
                for step in range(steps):
                    action = observer.act(obs, build_state_view(env, step))
                    if observer.ready and decision_offset is None:
                        decision_offset = step
                    if (observation_policy == "common_unlock" and decision_offset is not None
                            and step >= decision_offset + 4):
                        break
                    obs, _, terminated, truncated, _ = env.step(action)
                    observer.observe_reward(0.0)
                    trajectory.append(obs.copy())
                    if terminated or truncated:
                        break
                observations.extend(trajectory)
                lengths.append(len(trajectory) - 1)
                ids.extend([episode] * len(trajectory))
                decision_offsets.append(len(trajectory) - 1 if decision_offset is None else decision_offset)
        finally:
            env.close()
        np.savez_compressed(directory / f"{name}.npz", observations=np.asarray(observations, dtype=np.float32),
                            episode_lengths=np.asarray(lengths), episode_ids=np.asarray(ids),
                            episode_seeds=np.arange(seed_base, seed_base + episodes),
                            decision_offsets=np.asarray(decision_offsets),
                            episode_successes=np.zeros(episodes, dtype=bool), env_id=np.asarray(env_id))
        print(f"{name}: {episodes} episodes, {len(observations)} normalized observations", flush=True)
    manifest = dict(task_names=list(TASK_POLICIES), episodes_per_task=episodes, seed_base=seed_base,
                    observation_policy=observation_policy, collection_steps=steps,
                    observation_execution_version=RecognitionObserver.EXECUTION_VERSION,
                    reset_hook="none" if reset_hook is None else reset_hook.spec,
                    observer=None if recognition_root is None else {
                        "id": recognition_root.id, "policy_sha256": policy_hash(recognition_root.policy)},
                    success_labels="unused for recognition training")
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=500)
    parser.add_argument("--seed-base", type=int, default=96000)
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--observation-policy", choices=("rotate_right", "common_unlock"), default="rotate_right")
    parser.add_argument("--variant", choices=("original", "blue", "ball_near", "ball_far"), default="original")
    args = parser.parse_args()
    if args.episodes < 7 or args.steps < 1:
        parser.error("At least seven episodes and one collection step are required")
    hook = None
    if args.variant != "original":
        from scripts.eval_gru_variations import add_ball, recolour_key_and_door
        hook = recolour_key_and_door("blue") if args.variant == "blue" else add_ball(args.variant.split("_")[1])
    collect(args.output_dir, args.episodes, args.seed_base, args.steps, args.observation_policy, hook)


if __name__ == "__main__":
    main()
