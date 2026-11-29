"""The GRU task-identification pipeline (scripts/train_gru_task.py) on synthetic rollouts."""
import numpy as np
import pytest
import torch

from scripts.train_gru_task import (
    POLICIES, POLICY_TO_TASK, TASKS, WindowDataset, collate, load_episodes, split_episodes,
)

OBS_DIM = 147


def _write_rollouts(directory, n_episodes=10, seed=0, policies=POLICIES):
    """One .npz per policy in the layout collect_gru_ppo_rollouts.py writes."""
    rng = np.random.default_rng(seed)
    for policy in policies:
        lengths = rng.integers(1, 8, size=n_episodes)
        obs, ids = [], []
        for ep, length in enumerate(lengths):
            obs.append(rng.random((length + 1, OBS_DIM), dtype=np.float32))
            ids.extend([ep] * (length + 1))
        np.savez_compressed(
            directory / f"{policy}.npz",
            observations=np.concatenate(obs),
            episode_ids=np.asarray(ids, dtype=np.int64),
            episode_lengths=lengths.astype(np.int64),
            episode_seeds=np.arange(n_episodes, dtype=np.int64) + 20000,
            episode_successes=np.ones(n_episodes, dtype=bool),
        )


def test_every_policy_maps_to_a_task():
    assert set(POLICY_TO_TASK) == set(POLICIES)
    assert set(POLICY_TO_TASK.values()) == set(range(len(TASKS)))


def test_macro_accuracy_counts_tasks_instead_of_source_policies(monkeypatch):
    import scripts.train_gru_task as training
    from torch.utils.data import DataLoader
    model = torch.nn.Linear(1, 1)
    labels = torch.arange(len(TASKS))
    logits = torch.eye(len(TASKS)) * 20
    monkeypatch.setattr(training, "logits_for", lambda model, x, lengths: logits)
    batch = [(torch.zeros(1, OBS_DIM), int(label)) for label in labels]
    loader = DataLoader(batch, batch_size=len(TASKS), collate_fn=collate)
    result = training.evaluate(model, loader, "cpu")
    assert result["accuracy"] == 1.0
    assert result["macro_accuracy"] == 1.0
    assert len(result["per_task_accuracy"]) == len(TASKS)


def test_splits_are_disjoint_and_cover_every_task(tmp_path):
    _write_rollouts(tmp_path)
    episodes = load_episodes(tmp_path)
    assert len(episodes) == 10 * len(POLICIES)

    splits = split_episodes(episodes, seed=42)
    parts = [set(splits[name]) for name in ("train", "val", "test")]
    assert not (parts[0] & parts[1]) and not (parts[0] & parts[2]) and not (parts[1] & parts[2])
    assert set().union(*parts) == set(range(len(episodes)))
    for part in parts:
        assert {episodes[i]["label"] for i in part} == set(range(len(TASKS)))


def test_top_task_splits_keep_environment_seeds_disjoint(tmp_path):
    from scripts.task_roots import TASK_POLICIES
    mapping = {name: i for i, name in enumerate(TASK_POLICIES)}
    _write_rollouts(tmp_path, policies=mapping)
    episodes = load_episodes(tmp_path, mapping)
    assert {e["policy"] for e in episodes} == set(TASK_POLICIES)
    splits = split_episodes(episodes, seed=42, group_by_seed=True)
    seeds = [{episodes[i]["seed"] for i in splits[name]} for name in ("train", "val", "test")]
    assert not seeds[0] & seeds[1] and not seeds[0] & seeds[2] and not seeds[1] & seeds[2]
    for indices in splits.values():
        assert {episodes[i]["label"] for i in indices} == {0, 1, 2}


@pytest.mark.parametrize("seq_len", [1, 5, 20])
def test_windows_end_at_every_step_and_never_exceed_seq_len(tmp_path, seq_len):
    _write_rollouts(tmp_path)
    episodes = load_episodes(tmp_path)
    indices = list(range(len(episodes)))
    ds = WindowDataset(episodes, indices, seq_len)
    assert len(ds) == sum(len(e["observations"]) for e in episodes)

    for k in range(len(ds)):
        seq, label = ds[k]
        ep, end = ds.windows[k]
        assert seq.shape == (min(seq_len, end), OBS_DIM)
        assert torch.equal(seq, torch.from_numpy(episodes[ep]["observations"][end - len(seq):end]))
        assert label == episodes[ep]["label"]


def test_collate_pads_to_the_longest_window(tmp_path):
    _write_rollouts(tmp_path)
    episodes = load_episodes(tmp_path)
    ds = WindowDataset(episodes, list(range(len(episodes))), seq_len=5)
    batch = [ds[k] for k in range(8)]
    x, lengths, labels = collate(batch)

    assert x.shape == (8, int(lengths.max()), OBS_DIM)
    assert lengths.tolist() == [len(seq) for seq, _ in batch]
    assert labels.tolist() == [label for _, label in batch]
    for i, (seq, _) in enumerate(batch):
        assert torch.equal(x[i, :len(seq)], seq)
        assert not x[i, len(seq):].any()


def test_decision_windows_preserve_observation_history():
    observations = np.arange(5 * OBS_DIM, dtype=np.float32).reshape(5, OBS_DIM)
    episodes = [{"observations": observations, "label": 0, "decision_offset": 3}]
    dataset = WindowDataset(episodes, [0], seq_len=3)
    assert len(dataset) == 2
    seq, label = dataset[0]
    assert label == 0
    torch.testing.assert_close(seq, torch.from_numpy(observations[1:4]))


def test_incremental_subset_reuses_original_seed_splits(tmp_path):
    import json
    from scripts.train_gru_task import load_original_splits
    from scripts.task_roots import TASK_POLICIES
    mapping = {name: i for i, name in enumerate(TASK_POLICIES)}
    _write_rollouts(tmp_path, policies=mapping)
    episodes = load_episodes(tmp_path, mapping)
    splits = split_episodes(episodes, 42, group_by_seed=True)
    saved = {part: [{k: episodes[i][k] for k in ("policy", "episode_id", "seed")} for i in indices]
             for part, indices in splits.items()}
    path = tmp_path / "splits.json"
    path.write_text(json.dumps(saved))
    subset = load_episodes(tmp_path, {"unlock": 0})
    actual = load_original_splits(path, subset, allow_task_subset=True)
    for part, indices in actual.items():
        assert {subset[i]["seed"] for i in indices} == {episodes[i]["seed"] for i in splits[part]}


def test_training_entrypoint_warm_starts_an_expanded_task_head(tmp_path, monkeypatch):
    import json
    import sys
    import scripts.train_gru_task as training
    _write_rollouts(tmp_path, policies=("unlock", "doorkey"))
    (tmp_path / "manifest.json").write_text(json.dumps({"observation_policy": "common_unlock"}))
    first, second = tmp_path / "first", tmp_path / "second"
    common = ["train_gru_task", "--task-set", "top-level", "--data-dir", str(tmp_path),
              "--epochs", "1", "--batch-size", "32", "--seq-len", "20"]
    monkeypatch.setattr(sys, "argv", common + ["--tasks", "unlock", "--output-dir", str(first)])
    training.main()
    checkpoint = first / "gru_seq20_best.pt"
    monkeypatch.setattr(sys, "argv", common + ["--tasks", "unlock", "doorkey", "--replay-episodes", "2", "--warm-start",
                                              str(checkpoint), "--output-dir", str(second)])
    training.main()
    saved = torch.load(second / "gru_seq20_best.pt", weights_only=True)
    assert saved["task_names"] == ["unlock", "doorkey"]
    assert saved["model_state_dict"]["head.weight"].shape == (2, 64)
    assert saved["warm_start_sha256"] is not None
    assert saved["training"]["retained_episodes"] == 9
    assert saved["training"]["retained_old_observation_bytes"] > 0
