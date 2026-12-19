"""Paired colour and ball-distractor evaluations of the known-task GRU."""
import argparse
import json
from pathlib import Path

import torch
from minigrid.core.constants import COLOR_NAMES
from minigrid.core.world_object import Ball

from scripts.eval_task_routing import evaluate
from src.envs.subgoal_env import NO_HOOK, ResetHook
from src.training.node_trainer import execution_env_factory

TASK_ENVS = {
    "unlock": "MiniGrid-Unlock-v0",
    "doorkey": "MiniGrid-DoorKey-6x6-v0",
    "unlockpickup": "MiniGrid-UnlockPickup-v0",
}


def recolour_key_and_door(colour):
    if colour not in COLOR_NAMES:
        raise ValueError(f"Unknown colour {colour}")

    def apply(env):
        for obj in env.unwrapped.grid.grid:
            if obj is not None and obj.type in ("key", "door"):
                obj.color = colour

    return ResetHook(f"paired_key_door_colour:{colour}", apply)


def add_ball(placement):
    if placement not in ("near", "far"):
        raise ValueError("Ball placement must be near or far")

    def apply(env):
        u = env.unwrapped
        door_x = min(i % u.width for i, obj in enumerate(u.grid.grid)
                     if obj is not None and obj.type == "door")
        candidates = [(x, y) for x in range(1, int(door_x)) for y in range(1, u.height - 1)
                      if u.grid.get(x, y) is None and (x, y) != tuple(u.agent_pos)]
        if not candidates:
            raise ValueError("No empty cell for a ball in the starting room")
        candidates.sort(key=lambda p: (abs(p[0]-u.agent_pos[0]) + abs(p[1]-u.agent_pos[1]), p))
        pos = candidates[0] if placement == "near" else candidates[-1]
        u.put_obj(Ball("purple"), *pos)

    return ResetHook(f"purple_ball_start_room:{placement}", apply)


def run(checkpoint, suite, seed_base, episodes, output):
    variants = {"original": NO_HOOK}
    if suite == "colours":
        variants.update({colour: recolour_key_and_door(colour) for colour in COLOR_NAMES})
    else:
        variants.update({f"ball_{p}": add_ball(p) for p in ("near", "far")})
    report = dict(suite=suite, seed_base=seed_base, episodes_per_task=episodes, variants={})
    output.parent.mkdir(parents=True, exist_ok=True)
    for variant, hook in variants.items():
        factory = lambda name: execution_env_factory(TASK_ENVS[name], hook)()
        with torch.inference_mode():
            result = evaluate(checkpoint, seed_base, episodes, env_factory_for_task=factory)
        result["reset_hook"] = hook.spec
        report["variants"][variant] = result
        partial = output.with_suffix(".partial.json")
        partial.write_text(json.dumps(report, indent=2))
        for row in result["tasks"]:
            print(variant, row["task"], "identity", row["classification_accuracy"],
                  "observer", row["observer_success_rate"], "task", row["routed_success_rate"],
                  "oracle", row["oracle_success_rate"], flush=True)
    partial.replace(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--suite", choices=("colours", "balls"), required=True)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed-base", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("episodes must be positive")
    torch.set_num_threads(1)
    run(args.checkpoint, args.suite, args.seed_base, args.episodes, args.output)


if __name__ == "__main__":
    main()
