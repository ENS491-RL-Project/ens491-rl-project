"""Retrain get_key under the current semantics without publishing a frozen node."""
import argparse
import json
from pathlib import Path

from scripts.train_primitives import build_node, specs
from src.training.node_trainer import (
    bounded_rollout_budget,
    pooled_eval_fn,
    set_torch_threads,
    train_primitive,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=(42, 43, 44), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")

    set_torch_threads(1)
    reference_path = Path("runs/v2/0-1_get_key/meta.json")
    reference = json.loads(reference_path.read_text())
    spec = specs()["get_key"]
    node = build_node(spec, normalize=reference["normalize_obs"])
    if node.spec_hash() != reference["spec_hash"]:
        raise ValueError("Current get_key spec does not match the historical checkpoint")

    n_envs = 4 if args.smoke else reference["n_envs"]
    budget = 8_000 if args.smoke else reference["budget"]
    eval_every = 2_000 if args.smoke else reference["eval_every"]
    n_eval = 10 if args.smoke else reference["heldout"]["n_episodes"]
    report, _ = train_primitive(
        node, spec["env_ids"], spec["hook"], seed=args.seed, n_envs=n_envs, n_eval=n_eval,
        total_timesteps=bounded_rollout_budget(budget, n_envs=n_envs),
        eval_every=eval_every, normalize=node.normalize_obs, ppo_overrides=reference["ppo"],
    )
    heldout = pooled_eval_fn(
        node, spec["env_ids"], spec["hook"], n_episodes=n_eval, normalize=node.normalize_obs,
        seed_base=reference["heldout"]["seed_base"],
    )()
    report.update(
        smoke=args.smoke, nominal_budget=budget, heldout=heldout.as_dict(),
        reference=dict(path=str(reference_path), steps_trained=reference["steps_trained"],
                       success_rate=reference["heldout"]["success_rate"]),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    print(f"seed={args.seed} stable={report['stable']} steps={report['steps_trained']} "
          f"heldout={heldout.success_rate:.2f}", flush=True)


if __name__ == "__main__":
    main()
