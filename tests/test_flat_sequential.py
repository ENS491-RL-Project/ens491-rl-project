"""W4(b): `train_primitive` can start from given policy weights."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from src.envs.subgoal_env import NO_HOOK  # noqa: E402
from src.training.node_trainer import train_primitive  # noqa: E402
from train_flat_baseline import TASKS, build_flat_ppo  # noqa: E402


def _train(init=None, seed=1):
    node = build_flat_ppo("unlock")
    return train_primitive(
        node, [TASKS["unlock"]["env"]], NO_HOOK, total_timesteps=64, eval_every=32, n_eval=2,
        n_envs=2, seed=seed, ppo_overrides={"learning_rate": 0.0, "n_steps": 16, "batch_size": 16},
        init_policy_state=init)


def test_init_policy_state_is_loaded():
    _, source = _train(seed=1)
    src_state = {k: v.clone() for k, v in source.policy.state_dict().items()}
    report, model = _train(init=src_state, seed=2)   # lr 0: weights must stay the source's
    assert report["init_from_policy_state"] is True
    for k, v in model.policy.state_dict().items():
        assert torch.equal(v, src_state[k]), k


def test_default_starts_fresh():
    report, _ = _train()
    assert report["init_from_policy_state"] is False
