"""Calibrate a GRU on two disjoint validation seed groups and save a new checkpoint."""
import argparse
import hashlib
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from scripts.train_gru_task import WindowDataset, collate, load_episodes, load_original_splits, logits_for
from src.task_detection.calibration import choose_threshold, fit_temperature, selective_metrics
from src.task_detection.gru_identifier import GRUTaskIdentifier


def calibrate(checkpoint, data_dir, split_path, output):
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    episodes = load_episodes(data_dir, saved["policy_to_task"])
    splits = load_original_splits(split_path, episodes)
    val_seeds = sorted({episodes[i]["seed"] for i in splits["val"]})
    temperature_seeds, threshold_seeds = set(val_seeds[::2]), set(val_seeds[1::2])
    if not temperature_seeds or not threshold_seeds:
        raise ValueError("Both calibration seed groups must be nonempty")
    model = GRUTaskIdentifier(num_tasks=saved["num_tasks"], hidden_size=saved["hidden_size"])
    model.load_state_dict(saved["model_state_dict"])
    groups = []
    for seeds in (temperature_seeds, threshold_seeds):
        indices = [i for i in splits["val"] if episodes[i]["seed"] in seeds]
        loader = DataLoader(WindowDataset(episodes, indices, saved["seq_len"]), batch_size=128, collate_fn=collate)
        logits, labels = [], []
        with torch.inference_mode():
            for x, lengths, y in loader:
                logits.append(logits_for(model, x, lengths))
                labels.append(y)
        groups.append((torch.cat(logits).clone(), torch.cat(labels)))
    temperature = fit_temperature(*groups[0])
    choice = choose_threshold(*groups[1], temperature)
    saved["calibration"] = dict(temperature=temperature, threshold=choice["threshold"] if choice else 1.0,
        accepted=choice is not None, selected=choice,
        temperature_seeds=sorted(temperature_seeds), threshold_seeds=sorted(threshold_seeds),
        before=selective_metrics(*groups[1]), after=selective_metrics(*groups[1], temperature),
        parent_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest())
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    torch.save(saved, output)
    output.with_suffix(".json").write_text(json.dumps(saved["calibration"], indent=2))
    return saved["calibration"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--splits", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(calibrate(args.checkpoint, args.data_dir, args.splits, args.output), indent=2))


if __name__ == "__main__":
    main()
