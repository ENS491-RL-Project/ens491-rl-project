"""Budgeted mixed-distribution primitive candidates for the robustness plan."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path

from minigrid.core.constants import COLOR_NAMES

from scripts.eval_a5_handoff import load_pilot
from scripts.eval_gru_variations import recolour_key_and_door
from scripts.h7_nodes import BLOCKED
from scripts.train_get_key_b import handoff_hook
from scripts.train_primitives import DOORKEY, UNLOCK, build_node
from src.envs.subgoal_env import ResetHook, randomize_agent_pose
from src.skills.predicates import carrying, carrying_nothing
from src.training.node_trainer import bounded_rollout_budget, pooled_eval_fn, set_torch_threads, train_primitive
from src.training.run_store import policy_hash

def key_spec():
    makers = [load_pilot(seed, "move_blocker", "move_blocker_pilot")[0] for seed in (42, 43, 44)]
    hands = [handoff_hook(node) for node in makers]
    pose = randomize_agent_pose(anchor="key")

    def apply(env):
        u = env.unwrapped
        colour = COLOR_NAMES[u._rand_int(0, len(COLOR_NAMES))]
        recolour_key_and_door(colour)(env)
        if u.spec.id == BLOCKED and u._rand_float(0, 1) < 0.5:
            hands[u._rand_int(0, len(hands))](env)
        else:
            pose(env)

    pins = [policy_hash(node.policy) for node in makers]
    spec = dict(node_id="{0,12} get_key_robust", m=12, goal=carrying("key"),
        initiation=carrying_nothing(), timeout=120,
        env_ids=[UNLOCK, DOORKEY, BLOCKED, BLOCKED],
        hook=ResetHook("robust_key:uniform_colour:contexts=1/4:makers=" + ",".join(pins), apply))
    return spec


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--budget", type=int, default=1_000_000)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    package = args.output.with_name(args.output.stem + "_checkpoint")
    if args.output.exists() or package.exists():
        parser.error("Output already exists")
    set_torch_threads(1)
    spec = key_spec()
    node = build_node(spec)
    budget = bounded_rollout_budget(8192 if args.smoke else args.budget)
    report, _ = train_primitive(node, spec["env_ids"], spec["hook"], total_timesteps=budget,
                                eval_every=4096 if args.smoke else 20_000,
                                n_eval=8 if args.smoke else 50, n_envs=8, seed=args.seed, verbose=1)
    held = pooled_eval_fn(node, spec["env_ids"], spec["hook"], n_episodes=50, seed_base=20000)()
    report.update(spec_hash=node.spec_hash(), heldout=held.as_dict(), gate="pending per-context evaluation")
    report["requested_budget"] = 8192 if args.smoke else args.budget
    args.output.parent.mkdir(parents=True, exist_ok=True)
    package.mkdir(exist_ok=False)
    checkpoint = package / "policy_state_dict.pt"
    shutil.copy2(Path(report["run_dir"]) / "policy_state_dict.pt", checkpoint)
    report["checkpoint_path"] = str(checkpoint)
    report["checkpoint_sha256"] = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    args.output.write_text(json.dumps(report, indent=2))
    print(json.dumps({k: report[k] for k in ("stable", "steps_trained", "run_dir", "heldout")}), flush=True)


if __name__ == "__main__":
    main()
