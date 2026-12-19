"""Report W4(b) physical costs by stage, including the cost of its predecessors."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts.summarize_cost_ledger import iqm

TASKS = ("unlock", "doorkey", "unlockpickup", "blocked")
SEEDS = (42, 43, 44, 45, 46)


def summarize(runs: Path) -> dict:
    rows = []
    missing = []
    for seed in SEEDS:
        aggregate = runs / f"w4b_sequential_s{seed}.json"
        stages = json.loads(aggregate.read_text())["stages"] if aggregate.exists() else []
        cumulative = 0
        for index, task in enumerate(TASKS, start=1):
            if index <= len(stages):
                source = aggregate
                stage = stages[index - 1]
            else:
                source = runs / "baselines" / f"w4b_s{seed}" / f"stage{index}_{task}.json"
                if not source.exists():
                    missing.append(dict(seed=seed, stage=index, task=task))
                    cumulative = None
                    continue
                stage = json.loads(source.read_text())
            if (stage["seed"], stage["stage"], stage["task"]) != (seed, index, task):
                raise ValueError(f"Unexpected seed or stage in {source}")
            matrix = stage["matrix"]
            if set(matrix) != set(TASKS) or any(row["n_episodes"] != 100 for row in matrix.values()):
                raise ValueError(f"Incomplete development matrix in {source}")
            interactions = [stage.get("physical_training_env_steps"), stage.get("evaluation_env_steps")]
            interactions.extend(row.get("physical_env_steps") for row in matrix.values())
            exact = sum(interactions) if all(value is not None for value in interactions) else None
            cumulative = cumulative + exact if cumulative is not None and exact is not None else None
            rows.append(dict(
                seed=seed, stage=index, task=task, source=str(source), solved=stage["stable"],
                censored=not stage["stable"], learning_steps=stage["steps_trained"],
                physical_training_env_steps=interactions[0], physical_stopping_env_steps=interactions[1],
                physical_matrix_env_steps=(sum(interactions[2:])
                                           if all(value is not None for value in interactions[2:]) else None),
                physical_stage_env_steps=exact, physical_cumulative_env_steps=cumulative,
            ))

    rng = np.random.default_rng(20261207)
    curves = []
    for task in TASKS:
        group = [row for row in rows if row["task"] == task]
        entries = [row["physical_cumulative_env_steps"] for row in group]
        curve = dict(task=task, measured_seeds=len(group), expected_seeds=len(SEEDS),
                     solved_seeds=sum(row["solved"] for row in group))
        if len(group) != len(SEEDS) or any(value is None for value in entries):
            curve["interpretation"] = "incomplete"
        else:
            samples = rng.choice(entries, size=(2000, len(entries)), replace=True)
            curve.update(iqm=float(iqm(entries)),
                         ci95=np.percentile(iqm(samples), [2.5, 97.5]).tolist(),
                         interpretation=("budget lower bound" if any(row["censored"] for row in group)
                                         else "achieved cost"))
        curves.append(curve)
    return dict(scope="W4(b) flat PPO physical interactions through each stage",
                decision_0020_semantics="current; Proposed", rows=rows, missing=missing, curves=curves)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs/v2"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = summarize(args.runs)
    temporary = args.output.with_suffix(".tmp")
    temporary.write_text(json.dumps(result, indent=2) + "\n")
    temporary.replace(args.output)


if __name__ == "__main__":
    main()
