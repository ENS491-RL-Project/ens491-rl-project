"""Train accumulated-data GRU stages and evaluate old tasks after each addition."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

from scripts.task_roots import TASK_POLICIES


def command(arguments, log):
    with log.open("w") as stream:
        subprocess.run([sys.executable, "-u", "-m", *arguments], stdout=stream,
                       stderr=subprocess.STDOUT, check=True)


def run(seed, output, episodes, seed_base, data_dir=Path("data/gru/top_tasks_observer_20261129"),
        splits=Path("runs/v2/gru/top_tasks_observer_s42/gru_seq20_splits.json"), replay_episodes=None):
    output.mkdir(parents=True, exist_ok=False)
    tasks = list(TASK_POLICIES)
    previous = None
    stages = []
    for stage in range(1, len(tasks) + 1):
        directory = output / f"stage{stage}"
        arguments = ["scripts.train_gru_task", "--task-set", "top-level", "--tasks", *tasks[:stage],
                     "--data-dir", str(data_dir), "--seq-len", "20", "--epochs", "30", "--patience", "31",
                     "--seed", str(seed), "--original-splits",
                     str(splits),
                     "--output-dir", str(directory)]
        if previous is not None:
            arguments.extend(["--warm-start", str(previous)])
        if replay_episodes is not None:
            arguments.extend(["--replay-episodes", str(replay_episodes)])
        command(arguments, output / f"stage{stage}_training.log")
        checkpoint = directory / "gru_seq20_best.pt"
        report = directory / "online.json"
        command(["scripts.eval_task_routing", str(checkpoint), "--episodes", str(episodes),
                 "--seed-base", str(seed_base), "--output", str(report)], output / f"stage{stage}_evaluation.log")
        result = json.loads(report.read_text())
        stages.append(dict(stage=stage, checkpoint=str(checkpoint), tasks=[
            {k: row[k] for k in ("task", "classification_accuracy", "routed_success_rate", "mean_recognition_steps")}
            for row in result["tasks"]]))
        previous = checkpoint
        print("completed stage", stage, stages[-1]["tasks"], flush=True)
    joint = Path(f"runs/v2/gru/top_tasks_observer_s{seed}/gru_seq20_best.pt")
    command(["scripts.eval_task_routing", str(joint), "--episodes", str(episodes),
             "--seed-base", str(seed_base), "--output", str(output / "joint_control.json")],
            output / "joint_evaluation.log")
    command(["scripts.eval_task_routing", str(previous), "--episodes", str(episodes),
             "--seed-base", str(seed_base), "--interleaved", "--output", str(output / "switches.json")],
            output / "switch_evaluation.log")
    final = {row["task"]: row["classification_accuracy"] for row in stages[-1]["tasks"]}
    backward_transfer = {name: final[name] - stages[i]["tasks"][i]["classification_accuracy"]
                         for i, name in enumerate(tasks[:-1])}
    summary = dict(training_seed=seed, strategy="warm-start with accumulated labelled observation replay",
                   seed_base=seed_base, episodes_per_task=episodes, stages=stages,
                   old_task_identity_change=backward_transfer)
    (output / "summary.json").write_text(json.dumps(summary, indent=2))
    print("completed incremental run", seed, backward_transfer, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed-base", type=int, default=102000)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("data/gru/top_tasks_observer_20261129"))
    parser.add_argument("--splits", type=Path, default=Path("runs/v2/gru/top_tasks_observer_s42/gru_seq20_splits.json"))
    parser.add_argument("--replay-episodes", type=int)
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("episodes must be positive")
    run(args.seed, args.output, args.episodes, args.seed_base, args.data_dir, args.splits, args.replay_episodes)


if __name__ == "__main__":
    main()
