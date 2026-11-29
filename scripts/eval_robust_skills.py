"""Per-context gates for the mixed key candidate, preserving failed episodes."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import gymnasium as gym
import torch
from minigrid.core.constants import COLOR_NAMES

from scripts.eval_a5_handoff import load_pilot
from scripts.eval_gru_variations import recolour_key_and_door
from scripts.observe_system import episode
from scripts.train_get_key_b import handoff_hook
from scripts.train_primitives import DOORKEY, UNLOCK, build_node
from scripts.h7_nodes import BLOCKED
from scripts.train_robust_skills import key_spec
from src.envs.subgoal_env import ResetHook, compose, randomize_agent_pose
from src.training.node_trainer import attach_sb3_primitive_policy, execution_env_factory


class CaptureStart(gym.Wrapper):
    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        u = self.unwrapped
        objects = [o for o in u.grid.grid if o is not None]
        self.start = dict(colour=next(o.color for o in objects if o.type == "key"),
                          carrying=None if u.carrying is None else u.carrying.type,
                          balls=[[i % u.width, i // u.width] for i, o in enumerate(u.grid.grid)
                                 if o is not None and o.type == "ball"],
                          agent_pos=list(map(int, u.agent_pos)))
        return obs, info


def evaluate(report_path, output):
    report = json.loads(report_path.read_text())
    spec = key_spec()
    node = build_node(spec)
    if node.spec_hash() != report["spec_hash"]:
        raise ValueError("Candidate specification or reset-maker weights changed")
    attach_sb3_primitive_policy(node, UNLOCK, spec["hook"])
    checkpoint = Path(report.get("checkpoint_path", Path(report["run_dir"]) / "policy_state_dict.pt"))
    if report.get("checkpoint_sha256") and hashlib.sha256(checkpoint.read_bytes()).hexdigest() != report["checkpoint_sha256"]:
        raise ValueError("Candidate checkpoint checksum mismatch")
    state = torch.load(checkpoint, weights_only=True)
    node.policy.load_state_dict(state)

    def recolour(env):
        u = env.unwrapped
        recolour_key_and_door(COLOR_NAMES[u._rand_int(0, len(COLOR_NAMES))])(env)

    colour = ResetHook("uniform_key_door_colour", recolour)
    pose = compose(colour, randomize_agent_pose(anchor="key"))
    contexts = {"unlock": (UNLOCK, pose), "doorkey": (DOORKEY, pose), "blocked_start": (BLOCKED, pose)}
    for seed in (42, 43, 44):
        maker, _ = load_pilot(seed, "move_blocker", "move_blocker_pilot")
        contexts[f"handoff_{seed}"] = (BLOCKED, compose(colour, handoff_hook(maker)))
    seeds = json.loads(Path("runs/v2/development_plan_seeds.json").read_text())["skill_eval"]["seeds"]
    rows = {}
    for name, (env_id, hook) in contexts.items():
        env = CaptureStart(execution_env_factory(env_id, hook)())
        results = []
        try:
            for seed in seeds:
                result = episode(node, env, seed)
                results.append(dict(**result, initial=env.start))
        finally:
            env.close()
        by_colour = {}
        for c in COLOR_NAMES:
            selected = [r for r in results if r["initial"]["colour"] == c]
            by_colour[c] = dict(n=len(selected), successes=sum(r["success"] for r in selected))
        rate = sum(r["success"] for r in results)/len(results)
        rows[name] = dict(success_rate=rate, colours=by_colour,
                          failures=dict(Counter(r["label"] for r in results if not r["success"])), episodes=results)
        print(name, rate, flush=True)
    result = dict(training_report=str(report_path), stable=report["stable"], rows=rows,
                  accepted=report["stable"] and all(r["success_rate"] >= 0.9 for r in rows.values()),
                  reset_distribution="handoff rows conditional on successful reset-maker execution")
    output.write_text(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    evaluate(args.report, args.output)
