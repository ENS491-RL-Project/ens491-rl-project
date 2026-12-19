"""Train a 9-task GRU from 11 frozen PPO rollout datasets.

Run from the project root:
    python -m scripts.train_gru_task --seq-len 10
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from src.task_detection.gru_identifier import GRUTaskIdentifier
from src.training.device import VALID as DEVICES, resolve_device

POLICIES = (
    "get_key", "open_door", "go_to_goal", "get_key_yellow",
    "get_key_blue", "open_door_tk", "drop_held",
    "flat_unlock_ppo", "flat_doorkey_ppo", "unlock_door", "solve_doorkey",
)


TASKS = (
    "get_key", "open_door", "go_to_goal", "get_key_yellow", "get_key_blue",
    "open_door_tk", "drop_held", "unlock", "doorkey",
)
POLICY_TO_TASK = {
    "get_key": 0, "open_door": 1, "go_to_goal": 2,
    "get_key_yellow": 3, "get_key_blue": 4, "open_door_tk": 5,
    "drop_held": 6, "flat_unlock_ppo": 7, "unlock_door": 7,
    "flat_doorkey_ppo": 8, "solve_doorkey": 8,
}


def load_original_splits(path, episodes, *, allow_task_subset=False):
    with path.open(encoding="utf-8") as f:
        saved = json.load(f)
    lookup = {(e["policy"], int(e["episode_id"])): i for i, e in enumerate(episodes)}
    policies = {e["policy"] for e in episodes}
    result = {}
    all_indices = []
    for part in ("train", "val", "test"):
        result[part] = []
        for entry in saved[part]:
            if allow_task_subset and entry["policy"] not in policies:
                continue
            key = (entry["policy"], int(entry["episode_id"]))
            i = lookup[key]
            assert episodes[i]["seed"] == int(entry["seed"]), key
            result[part].append(i)
        all_indices.extend(result[part])
    assert len(all_indices) == len(set(all_indices)) == len(episodes), "Split mismatch"
    return result


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_episodes(data_dir, policy_to_task=None):
    policy_to_task = POLICY_TO_TASK if policy_to_task is None else policy_to_task
    episodes = []
    for policy, label in policy_to_task.items():
        path = data_dir / f"{policy}.npz"
        if not path.exists():
            raise FileNotFoundError(f"Missing PPO dataset: {path}")
        with np.load(path, allow_pickle=False) as d:
            obs = d["observations"]
            lengths = d["episode_lengths"]
            ids = d["episode_ids"]
            seeds = d["episode_seeds"]
            successes = d["episode_successes"]
            decision_offsets = d["decision_offsets"] if "decision_offsets" in d else np.zeros(len(lengths), dtype=int)
            if len(decision_offsets) != len(lengths) or np.any(decision_offsets < 0) or np.any(decision_offsets > lengths):
                raise ValueError("Decision offsets must lie inside each episode")
            assert obs.ndim == 2 and obs.shape[1] == 147
            assert len(ids) == len(obs)
            assert len(seeds) == len(successes) == len(lengths)
            assert len(obs) == int(lengths.sum()) + len(lengths)
            assert np.array_equal(np.bincount(ids, minlength=len(lengths)), lengths + 1)
            assert np.isfinite(obs).all()
            offset = 0
            for ep_id, length in enumerate(lengths):
                count = int(length) + 1
                seq = obs[offset:offset + count].copy()
                assert len(seq) == count and np.all(ids[offset:offset + count] == ep_id)
                episodes.append({
                    "policy": policy, "label": label, "episode_id": ep_id,
                    "seed": int(seeds[ep_id]), "success": bool(successes[ep_id]),
                    "observations": seq,
                    "decision_offset": int(decision_offsets[ep_id]),
                })
                offset += count
            assert offset == len(obs)
    return episodes


def split_episodes(episodes, seed, *, group_by_seed=False):
    rng = np.random.default_rng(seed)
    result = {"train": [], "val": [], "test": []}
    if group_by_seed:
        seeds = np.array(sorted({e["seed"] for e in episodes}))
        if len(seeds) < 7:
            raise ValueError("Need at least 7 distinct seeds for nonempty splits")
        rng.shuffle(seeds)
        train_end = int(0.70 * len(seeds))
        val_end = train_end + int(0.15 * len(seeds))
        for name, selected in zip(result, (seeds[:train_end], seeds[train_end:val_end], seeds[val_end:])):
            selected = set(selected.tolist())
            result[name] = [i for i, e in enumerate(episodes) if e["seed"] in selected]
        return result
    for label in sorted({e["label"] for e in episodes}):
        indices = np.array([i for i, e in enumerate(episodes) if e["label"] == label])
        if len(indices) < 7:
            raise ValueError("Need at least 7 episodes per policy for nonempty splits")
        rng.shuffle(indices)
        n = len(indices)
        n_train = int(0.70 * n)
        n_val = int(0.15 * n)
        result["train"].extend(indices[:n_train].tolist())
        result["val"].extend(indices[n_train:n_train + n_val].tolist())
        result["test"].extend(indices[n_train + n_val:].tolist())
    return result


class WindowDataset(Dataset):
    """All prefix-ending windows, including short early-episode windows."""
    def __init__(self, episodes, episode_indices, seq_len):
        self.episodes = episodes
        self.seq_len = seq_len
        self.windows = []
        for ep_index in episode_indices:
            n_obs = len(episodes[ep_index]["observations"])
            for end in range(episodes[ep_index].get("decision_offset", 0) + 1, n_obs + 1):
                self.windows.append((ep_index, end))

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, index):
        ep_index, end = self.windows[index]
        e = self.episodes[ep_index]
        seq = e["observations"][max(0, end - self.seq_len):end]
        return torch.from_numpy(seq.copy()).float(), e["label"]


def collate(batch):
    lengths = torch.tensor([len(seq) for seq, _ in batch], dtype=torch.long)
    padded = torch.zeros(len(batch), max(lengths).item(), 147, dtype=torch.float32)
    labels = torch.tensor([label for _, label in batch], dtype=torch.long)
    for i, (seq, _) in enumerate(batch):
        padded[i, :len(seq)] = seq
    return padded, lengths, labels


def balanced_sampler(dataset, episodes, seed, num_samples=None):
    # Equal total weight per task; equal episode weight within each task.
    episodes_per_policy = np.bincount(
        [episodes[i]["label"] for i in {ep for ep, _ in dataset.windows}],
        minlength=max(e["label"] for e in episodes) + 1,
    )
    windows_per_episode = {}
    for ep, _ in dataset.windows:
        windows_per_episode[ep] = windows_per_episode.get(ep, 0) + 1
    weights = [
        1.0 / (episodes_per_policy[episodes[ep]["label"]] * windows_per_episode[ep])
        for ep, _ in dataset.windows
    ]
    assert np.all(episodes_per_policy > 0)
    generator = torch.Generator().manual_seed(seed)
    return WeightedRandomSampler(
        torch.tensor(weights, dtype=torch.double),
        num_samples=len(dataset) if num_samples is None else num_samples,
        replacement=True, generator=generator,
    )


def limit_replay(episodes, indices, old_task_count, quota, seed):
    """Select old-task episodes only from the supplied training partition."""
    if quota is None:
        return list(indices)
    if quota < 1:
        raise ValueError("Replay quota must be positive")
    rng = np.random.default_rng(seed)
    retained = {i for i in indices if episodes[i]["label"] >= old_task_count}
    for label in range(old_task_count):
        candidates = [i for i in indices if episodes[i]["label"] == label]
        retained.update(rng.choice(candidates, min(quota, len(candidates)), replace=False).tolist())
    return [i for i in indices if i in retained]


def logits_for(model, x, lengths):
    packed = pack_padded_sequence(
        x, lengths.cpu(), batch_first=True, enforce_sorted=False,
    )
    _, hidden = model.gru(packed)
    return model.head(hidden[-1])


def evaluate(model, loader, device, num_tasks=None):
    num_tasks = len(TASKS) if num_tasks is None else num_tasks
    model.eval()
    total_loss = 0.0
    correct = np.zeros(num_tasks, dtype=np.int64)
    totals = np.zeros(num_tasks, dtype=np.int64)
    with torch.no_grad():
        for x, lengths, y in loader:
            x, y = x.to(device), y.to(device)
            logits = logits_for(model, x, lengths)
            total_loss += nn.functional.cross_entropy(logits, y, reduction="sum").item()
            predictions = logits.argmax(dim=1)
            y_np = y.cpu().numpy()
            pred_np = predictions.cpu().numpy()
            for label in range(num_tasks):
                mask = y_np == label
                totals[label] += int(mask.sum())
                correct[label] += int((pred_np[mask] == label).sum())
    return {
        "loss": total_loss / max(1, int(totals.sum())),
        "accuracy": float(correct.sum() / max(1, totals.sum())),
        "macro_accuracy": float(np.mean(correct / np.maximum(totals, 1))),
        "per_task_accuracy": (correct / np.maximum(totals, 1)).tolist(),
        "counts": totals.tolist(),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data/gru/ppo_pilot"))
    parser.add_argument("--seq-len", type=int, default=10)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    # Reuse the splits of an earlier run (e.g. train_gru_ppo --seq-len 20) to compare models on the
    # same test episodes; without it the episodes are split fresh from --seed.
    parser.add_argument("--original-splits", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("models/gru_task_500"))
    parser.add_argument("--device", choices=DEVICES, default="cpu")
    parser.add_argument("--task-set", choices=("legacy", "top-level"), default="legacy")
    parser.add_argument("--tasks", nargs="+", help="Ordered subset of top-level tasks for incremental experiments")
    parser.add_argument("--warm-start", type=Path, help="Previous-stage checkpoint with a matching task-label prefix")
    parser.add_argument("--replay-episodes", type=int, help="Retained training episodes per old task")
    args = parser.parse_args()
    if args.seq_len < 1 or args.epochs < 1 or args.batch_size < 1 or args.patience < 1:
        parser.error("seq-len, epochs, batch-size, and patience must be positive")
    set_seed(args.seed)
    device = torch.device(resolve_device(args.device))
    tasks, policy_to_task = TASKS, POLICY_TO_TASK
    if args.task_set == "top-level":
        from scripts.task_roots import TASK_POLICIES
        tasks = tuple(args.tasks or TASK_POLICIES)
        if len(set(tasks)) != len(tasks) or any(name not in TASK_POLICIES for name in tasks):
            parser.error("tasks must be distinct known top-level task names")
        policy_to_task = {name: i for i, name in enumerate(tasks)}
    elif args.tasks or args.warm_start or args.replay_episodes is not None:
        parser.error("tasks and warm-start require the top-level task set")
    episodes = load_episodes(args.data_dir, policy_to_task)
    observation_policy = "rotate_right"
    if args.task_set == "top-level":
        manifest = json.loads((args.data_dir / "manifest.json").read_text())
        observation_policy = manifest["observation_policy"]
        if observation_policy not in ("rotate_right", "common_unlock"):
            parser.error("Unsupported collection observation policy")
    splits = (load_original_splits(args.original_splits, episodes, allow_task_subset=bool(args.tasks)) if args.original_splits
              else split_episodes(episodes, args.seed, group_by_seed=args.task_set == "top-level"))
    assert len(set(splits["train"]) & set(splits["val"])) == 0
    assert len(set(splits["train"]) & set(splits["test"])) == 0
    assert len(set(splits["val"]) & set(splits["test"])) == 0
    full_training_windows = len(WindowDataset(episodes, splits["train"], args.seq_len))
    previous = torch.load(args.warm_start, map_location="cpu", weights_only=True) if args.warm_start else None
    old_task_count = len(previous["task_names"]) if previous else 0
    all_training_indices = set(splits["train"])
    splits["train"] = limit_replay(episodes, splits["train"], old_task_count,
                                   args.replay_episodes, args.seed)
    replay_bytes = sum(episodes[i]["observations"].nbytes for i in splits["train"]
                       if episodes[i]["label"] < old_task_count)
    for index in all_training_indices - set(splits["train"]):
        episodes[index]["observations"] = np.empty((0, 147), dtype=np.float32)

    datasets = {name: WindowDataset(episodes, indices, args.seq_len) for name, indices in splits.items()}
    train_loader = DataLoader(datasets["train"], batch_size=args.batch_size,
                              sampler=balanced_sampler(datasets["train"], episodes, args.seed,
                                                       num_samples=full_training_windows), collate_fn=collate)
    val_loader = DataLoader(datasets["val"], batch_size=args.batch_size, shuffle=False, collate_fn=collate)
    test_loader = DataLoader(datasets["test"], batch_size=args.batch_size, shuffle=False, collate_fn=collate)
    if args.warm_start:
        old_names = previous["task_names"]
        if (not old_names or list(tasks[:len(old_names)]) != old_names
                or previous["obs_dim"] != 147 or previous["hidden_size"] != 64):
            parser.error("warm-start task labels and architecture must match the new task prefix")
        if previous.get("routing", {}).get("observation_policy") != observation_policy:
            parser.error("warm-start observation policy must match the dataset")
    model = GRUTaskIdentifier(obs_dim=147, hidden_size=64,
                              num_tasks=len(previous["task_names"]) if previous else len(tasks), lr=args.lr)
    if previous:
        model.load_state_dict(previous["model_state_dict"])
        model.register_new_task(len(tasks) - 1)
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    best_loss, best_state, best_epoch, bad_epochs = float("inf"), None, 0, 0
    updates = 0
    print(f"Device: {device} | sequence length: {args.seq_len}")
    for name in ("train", "val", "test"):
        print(f"{name}: {len(splits[name])} episodes, {len(datasets[name])} windows")
    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_sum = 0.0
        seen = 0
        for x, lengths, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = nn.functional.cross_entropy(logits_for(model, x, lengths), y)
            loss.backward()
            optimizer.step()
            updates += 1
            loss_sum += loss.item() * len(y)
            seen += len(y)
        val = evaluate(model, val_loader, device, len(tasks))
        print(f"Epoch {epoch:02d} | train_loss={loss_sum/max(1,seen):.4f} | "
              f"val_loss={val['loss']:.4f} | val_acc={val['accuracy']:.3f} | "
              f"val_macro={val['macro_accuracy']:.3f}")
        if val["loss"] < best_loss:
            best_loss, best_state, best_epoch, bad_epochs = val["loss"], copy.deepcopy(model.state_dict()), epoch, 0
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                print("Early stopping")
                break
    model.load_state_dict(best_state)
    test = evaluate(model, test_loader, device, len(tasks))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    model_path = args.output_dir / f"gru_seq{args.seq_len}_best.pt"
    split_path = args.output_dir / f"gru_seq{args.seq_len}_splits.json"
    torch.save({"model_state_dict": best_state, "obs_dim": 147, "hidden_size": 64,
                "num_tasks": len(tasks), "seq_len": args.seq_len,
                "policy_names": list(policy_to_task), "task_names": list(tasks),
                "policy_to_task": policy_to_task, "best_epoch": best_epoch, "seed": args.seed,
                "warm_start_sha256": hashlib.sha256(args.warm_start.read_bytes()).hexdigest() if args.warm_start else None,
                "observer": manifest.get("observer") if args.task_set == "top-level" else None,
                "observation_execution_version": manifest.get("observation_execution_version", 1)
                if args.task_set == "top-level" else None,
                "training": {"updates": updates, "epochs": epoch, "replay_episodes": args.replay_episodes,
                             "retained_old_observation_bytes": replay_bytes,
                             "windows_per_epoch": full_training_windows,
                             "retained_episodes": len(splits["train"])},
                "routing": {"observation_policy": observation_policy,
                            "min_observations": 1 if observation_policy == "common_unlock" else 20,
                            "confirmation_steps": 1 if observation_policy == "common_unlock" else 3}
                if args.task_set == "top-level" else {}}, model_path)
    (args.output_dir / f"gru_seq{args.seq_len}_metrics.json").write_text(json.dumps(test, indent=2))
    split_info = {
        name: [{"policy": episodes[i]["policy"], "episode_id": int(episodes[i]["episode_id"]),
                "seed": int(episodes[i]["seed"]), "success": bool(episodes[i]["success"])}
               for i in indices]
        for name, indices in splits.items()
    }
    split_path.write_text(json.dumps(split_info, indent=2), encoding="utf-8")
    print("\n=== FINAL TEST ===")
    print(f"Best epoch: {best_epoch} | accuracy: {test['accuracy']:.4f} | macro: {test['macro_accuracy']:.4f}")
    for name, accuracy, count in zip(tasks, test["per_task_accuracy"], test["counts"]):
        print(f"{name:22s}: accuracy={accuracy:.3f}, windows={count}")
    print(f"Saved model: {model_path}\nSaved splits: {split_path}")


if __name__ == "__main__":
    main()
