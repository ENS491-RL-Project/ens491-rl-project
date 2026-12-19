"""Aggregate unique training attempts and report IQM/bootstrap curves with censoring."""
import argparse
import json
from pathlib import Path

import numpy as np


def iqm(values):
    """25-percent trimmed mean, using integer tail trimming for finite samples."""
    ordered = np.sort(values, axis=-1)
    count = ordered.shape[-1]
    trim = count // 4
    return ordered[..., trim:count-trim].mean(axis=-1)


def attempt_cost(report):
    training = report.get("physical_training_env_steps")
    evaluation = report.get("evaluation_env_steps")
    heldout = report.get("heldout", {}).get("physical_env_steps")
    exact = None if None in (training, evaluation, heldout) else training + evaluation + heldout
    own = report.get("env_steps_own", report.get("steps_trained", 0))
    return dict(exact_env_steps=exact, known_learning_steps=own, wall_seconds=report.get("wall_seconds"))


def trial_cost(trial):
    reports = {}
    for path in trial["run_reports"]:
        report = json.loads(Path(path).read_text())
        key = report.get("run_id", str(Path(path).resolve()))
        reports[key] = report
    costs = [attempt_cost(report) for report in reports.values()]
    extra_evaluations = trial.get("extra_evaluations", [])
    complete = all(row["exact_env_steps"] is not None for row in costs)
    complete = complete and all(row.get("physical_env_steps") is not None for row in extra_evaluations)
    return dict(arm=trial["arm"], seed=trial["seed"], task=trial["task"], solved=trial["solved"],
                censored=not trial["solved"], unique_attempts=len(costs),
                exact_env_steps=(sum(row["exact_env_steps"] for row in costs)
                                 + sum(row["physical_env_steps"] for row in extra_evaluations)) if complete else None,
                known_learning_steps=sum(row["known_learning_steps"] for row in costs),
                measured_training_wall_seconds=sum(row["wall_seconds"] or 0 for row in costs),
                accounting_complete=complete)


def summarize(trials, bootstrap_samples=2000, seed=20261129):
    rows = [trial_cost(trial) for trial in trials]
    groups = []
    rng = np.random.default_rng(seed)
    for arm, task in sorted({(r["arm"], r["task"]) for r in rows}):
        selected = [r for r in rows if r["arm"] == arm and r["task"] == task]
        if len({r["seed"] for r in selected}) != len(selected):
            raise ValueError("Each arm/task must have one record per training seed")
        values = np.asarray([r["exact_env_steps"] for r in selected], dtype=float)
        if np.isnan(values).any():
            groups.append(dict(arm=arm, task=task, status="incomplete physical-interaction accounting"))
            continue
        samples = rng.choice(values, size=(bootstrap_samples, len(values)), replace=True)
        statistics = iqm(samples)
        groups.append(dict(arm=arm, task=task, training_seeds=len(values),
                           iqm=float(iqm(values)),
                           ci95=np.percentile(statistics, [2.5, 97.5]).tolist(),
                           censored=any(r["censored"] for r in selected),
                           interpretation="budget lower bound" if any(r["censored"] for r in selected) else "achieved cost"))
    return dict(rows=rows, curves=groups, iqm="25 percent trimmed mean", bootstrap_samples=bootstrap_samples)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path, help="List of arm/seed/task/solved/run_reports records")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(summarize(json.loads(args.manifest.read_text())), indent=2))
