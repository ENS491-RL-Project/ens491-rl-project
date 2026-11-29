"""
0017 option 1, stage 1: `{0,11} get_key_b`, a get_key trained on the real move_blocker handoff.

Plan: docs/plans/2026-11-29_get_key_b_plan.md. Always --no-freeze: nothing is registered.

    python scripts/train_get_key_b.py --smoke
    python scripts/train_get_key_b.py --seed 42
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from src.envs.obs import apply_obs_pipeline  # noqa: E402
from src.envs.subgoal_env import ResetHook, UnsuitableLayout, randomize_agent_pose  # noqa: E402
from src.skills.predicates import carrying, carrying_nothing  # noqa: E402
from src.skills.state import build_state_view  # noqa: E402
from src.training.device import describe  # noqa: E402
from src.training.evaluation import heldout_seeds  # noqa: E402
from src.training.node_trainer import pooled_eval_fn, set_torch_threads, train_primitive  # noqa: E402
from diagnose_w1a_handoff import current_obs  # noqa: E402
from eval_a5_handoff import load_pilot  # noqa: E402
from eval_h7_preflight import chain  # noqa: E402
from h7_nodes import BLOCKED, RUNS  # noqa: E402
from train_primitives import build_node  # noqa: E402

P_HANDOFF = 0.5


def handoff_hook(mb) -> ResetHook:
    """The real start, then the learned move_blocker (argmax); kept only if it reached its own goal."""
    roll = chain(mb)

    def fn(env):
        roll(apply_obs_pipeline(env), current_obs(apply_obs_pipeline(env)))
        if not mb.goal(build_state_view(env, 0)):
            raise UnsuitableLayout("move_blocker handoff did not reach its goal")

    return ResetHook(f"handoff:{mb.id}:argmax", fn)


def mixture_hook(mb) -> ResetHook:
    hand, other = handoff_hook(mb), randomize_agent_pose(anchor="key")

    def fn(env):
        (hand if env.unwrapped._rand_float(0, 1) < P_HANDOFF else other)(env)

    return ResetHook(f"mix:p={P_HANDOFF}:[{hand.spec}]|[{other.spec}]", fn)


def build_get_key_b(maker_seed: int = 42):
    mb, _ = load_pilot(maker_seed, "move_blocker", "move_blocker_pilot")
    hook = mixture_hook(mb)
    spec = dict(node_id="{0,11} get_key_b", m=11, goal=carrying("key"), initiation=carrying_nothing(),
                timeout=120, env_ids=[BLOCKED], hook=hook)
    return build_node(spec), spec


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--torch-threads", type=int, default=1)
    args = ap.parse_args()
    budget, eval_every, n_envs, n_eval = (8_000, 4_096, 4, 10) if args.smoke else (600_000, 20_000, 8, 50)
    print(describe(), f"\ntorch threads: {set_torch_threads(args.torch_threads)}")
    node, spec = build_get_key_b()
    print(f"{node.id} hook={spec['hook'].spec} seed={args.seed} budget={budget:,}")
    report, _ = train_primitive(node, spec["env_ids"], spec["hook"], total_timesteps=budget,
                                eval_every=eval_every, n_eval=n_eval, n_envs=n_envs, seed=args.seed,
                                device="cpu", verbose=1)
    report["spec_hash"] = node.spec_hash()
    held = pooled_eval_fn(node, spec["env_ids"], spec["hook"], n_episodes=n_eval,
                          seed_base=heldout_seeds(1)[0])()
    report["heldout"] = held.as_dict()
    print(f"  steps={report['steps_trained']:,} stable={report['stable']}  held-out: {held}")
    if not args.smoke:
        path = RUNS / f"get_key_b_pilot_s{args.seed}.json"
        path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"wrote {path.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
