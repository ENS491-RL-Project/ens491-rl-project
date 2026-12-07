"""Recompute the W8 development matrix from archived paired routing episodes."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

TASKS = ("unlock", "doorkey", "unlockpickup")
TRAINING_SEEDS = (42, 43, 44)
NUM_EPISODES = 100
MAX_GAP = 5


def summarize(runs: Path, reports: Path | None = None) -> dict:
    rows = []
    root_records = {}
    common_seeds = None
    rng = np.random.default_rng(20261207)
    for seed in TRAINING_SEEDS:
        for stage in range(1, len(TASKS) + 1):
            directory = runs / "gru" / f"plan2_replay_full_s{seed}" / f"stage{stage}"
            source = (directory / "online.json" if reports is None
                      else reports / f"s{seed}_stage{stage}.json")
            report = json.loads(source.read_text())
            digest = hashlib.sha256((directory / "gru_seq20_best.pt").read_bytes()).hexdigest()
            if report["checkpoint_sha256"] != digest:
                raise ValueError(f"Checkpoint hash mismatch in {source}")
            tasks = report["tasks"]
            if tuple(row["task"] for row in tasks) != TASKS[:stage]:
                raise ValueError(f"Unexpected tasks in {source}")
            for task, root in report["roots"].items():
                if root_records.setdefault(task, root) != root:
                    raise ValueError(f"Root changed for {task} in {source}")
            expected_seeds = list(range(report["seed_base"], report["seed_base"] + NUM_EPISODES))
            if common_seeds is None:
                common_seeds = expected_seeds
            if expected_seeds != common_seeds or report["episodes_per_task"] != NUM_EPISODES:
                raise ValueError(f"Inconsistent evaluation seeds in {source}")
            for task_id, task in enumerate(tasks):
                episodes = task["episodes"]
                if [episode["seed"] for episode in episodes] != expected_seeds:
                    raise ValueError(f"Incomplete paired episodes for {task['task']} in {source}")
                oracle = np.array([int(episode["oracle_success"]) for episode in episodes])
                routed = np.array([int(episode["task_success"]) for episode in episodes])
                differences = oracle - routed
                oracle_only = int((differences == 1).sum())
                routed_only = int((differences == -1).sum())
                interval = np.percentile(
                    rng.choice(differences, size=(2000, NUM_EPISODES)).mean(axis=1),
                    [2.5, 97.5],
                )
                delays = [episode["recognition_steps"] for episode in episodes
                          if episode["recognition_steps"] is not None]
                matched = [episode["oracle_after_same_wait_success"] for episode in episodes
                           if episode["oracle_after_same_wait_success"] is not None]
                is_old = task_id < stage - 1
                rows.append(dict(
                    training_seed=seed, stage=stage, task=task["task"], old_task=is_old,
                    supplied_successes=int(oracle.sum()), routed_successes=int(routed.sum()),
                    supplied_only=oracle_only, routed_only=routed_only,
                    gap_pp=oracle_only - routed_only, gap_ci95_pp=(100 * interval).tolist(),
                    meets_old_task_gate=oracle_only - routed_only <= MAX_GAP if is_old else None,
                    correct_identity=sum(ep["predicted_task"] == task_id for ep in episodes),
                    unknown=sum(ep["predicted_task"] < 0 for ep in episodes),
                    wrong_root=sum(ep["selected_root"] is not None and
                                   ep["selected_root"] != report["roots"][task["task"]]["id"]
                                   for ep in episodes),
                    solved_by_observer=sum(ep["task_reached_before_selection"] is True for ep in episodes),
                    root_goal_reached=sum(ep["root_goal_reached"] is True for ep in episodes),
                    matched_wait_successes=sum(matched), matched_wait_episodes=len(matched),
                    mean_recognition_steps=float(np.mean(delays)) if delays else None,
                    source=str(source), checkpoint_sha256=digest,
                ))
    old = [row for row in rows if row["old_task"]]
    return dict(
        scope=("archived development episodes; episode-start routing" if reports is None
               else "paired development episodes; episode-start routing"),
        evaluation_seeds=common_seeds, max_gap_pp=MAX_GAP, bootstrap_samples=2000,
        passed_old_task_rows=sum(row["meets_old_task_gate"] for row in old),
        total_old_task_rows=len(old), worst_old_task_gap_pp=max(row["gap_pp"] for row in old),
        roots=root_records, rows=rows,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs/v2"))
    parser.add_argument("--reports", type=Path,
                        help="Use s<seed>_stage<stage>.json reports outside the checkpoint directories")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = summarize(args.runs, args.reports)
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(f"Old-task rows passing: {result['passed_old_task_rows']}/{result['total_old_task_rows']}")


if __name__ == "__main__":
    main()
