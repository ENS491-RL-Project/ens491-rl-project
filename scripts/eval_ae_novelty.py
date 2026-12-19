"""Leave-one-task-out shared/per-task AE novelty with known-only calibration."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from scripts.train_gru_task import load_episodes, split_episodes
from scripts.task_roots import TASK_POLICIES
from src.task_detection.autoencoder import AutoencoderModule


def observations(episode):
    return torch.from_numpy(episode["observations"][episode.get("decision_offset", 0):]).float()


def fit(episodes, seed):
    torch.manual_seed(seed)
    model = AutoencoderModule()
    data = torch.cat([observations(e) for e in episodes])
    generator = torch.Generator().manual_seed(seed)
    for _ in range(30):
        order = torch.randperm(len(data), generator=generator)
        for batch in order.split(64):
            model.train_on_batch(data[batch])
    return model


def run(data_dir, test_dirs, output, seed):
    mapping = {name: i for i, name in enumerate(TASK_POLICIES)}
    episodes = load_episodes(data_dir, mapping)
    splits = split_episodes(episodes, 42, group_by_seed=True)
    tests = {name: load_episodes(path, mapping) for name, path in test_dirs.items()}
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for withheld in range(len(mapping)):
        known = [label for label in mapping.values() if label != withheld]
        for strategy in ("shared", "per_task"):
            models = {}
            for label in ([None] if strategy == "shared" else known):
                training = [episodes[i] for i in splits["train"] if episodes[i]["label"] in known
                            and (label is None or episodes[i]["label"] == label)]
                models[label] = fit(training, seed)
            calibrated = []
            for label in known:
                model = models[None if strategy == "shared" else label]
                errors = []
                for i in splits["val"]:
                    if episodes[i]["label"] == label:
                        errors.extend(model.compute_errors(observations(episodes[i])))
                model.update_threshold(errors)
                calibrated.append((label, model, model.threshold))
            prefix = f"heldout{withheld}_{strategy}"
            torch.save({str(label): dict(state_dict=model.state_dict(), threshold=threshold)
                        for label, model, threshold in calibrated}, output / f"{prefix}.pt")
            for variant, test in tests.items():
                scores, labels, records = [], [], []
                for episode in test:
                    normalized = [np.asarray(model.compute_errors(observations(episode))) / max(threshold, 1e-12)
                                  for _, model, threshold in calibrated]
                    curve = np.min(normalized, axis=0)
                    score = float(np.mean(curve))
                    novel = episode["label"] == withheld
                    scores.append(score)
                    labels.append(novel)
                    indices = np.flatnonzero(curve > 1)
                    records.append(dict(task=episode["policy"], seed=episode["seed"], novel=novel,
                                        score=score, predicted_novel=score > 1,
                                        first_threshold_crossing=int(indices[0]) if len(indices) else None,
                                        first_crossing_env_step=(episode.get("decision_offset", 0) + int(indices[0]))
                                        if len(indices) else None))
                scores, labels = np.asarray(scores), np.asarray(labels)
                positive, negative = scores[labels], scores[~labels]
                auc = float((positive[:, None] > negative).mean() + 0.5*(positive[:, None] == negative).mean())
                fpr, tpr = float((negative > 1).mean()), float((positive > 1).mean())
                row = dict(withheld=list(mapping)[withheld], strategy=strategy, variant=variant,
                           auc=auc, fpr=fpr, tpr=tpr, automatic_trigger_eligible=auc >= 0.9 and fpr <= 0.05 and tpr >= 0.8,
                           thresholds={str(label): threshold for label, _, threshold in calibrated}, episodes=records)
                rows.append(row)
                print(prefix, variant, "AUC", round(auc, 3), "FPR", round(fpr, 3), "TPR", round(tpr, 3), flush=True)
    report = dict(seed=seed, score="mean of minimum per-known-task normalized reconstruction errors over decision observations",
                  training_manifest=json.loads((data_dir / "manifest.json").read_text()),
                  test_manifests={name: json.loads((path / "manifest.json").read_text()) for name, path in test_dirs.items()},
                  calibration="known validation observations, mean + 2 sample standard deviations", rows=rows)
    (output / "report.json").write_text(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--test-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    torch.set_num_threads(1)
    tests = {variant: args.test_root / variant for variant in ("original", "blue", "ball_near", "ball_far")}
    run(args.data_dir, tests, args.output, args.seed)


if __name__ == "__main__":
    main()
