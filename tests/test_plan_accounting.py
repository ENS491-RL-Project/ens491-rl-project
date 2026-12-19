import json

import pytest

from scripts.summarize_cost_ledger import attempt_cost, iqm, summarize, trial_cost
from src.envs.accounting import physical_steps
from src.envs.subgoal_env import ResetHook
from src.skills.node import NEVER, SkillNode
from src.training.evaluation import evaluate_node
from src.training.node_trainer import bounded_rollout_budget, subgoal_env_factory


class Action:
    def act(self, obs, deterministic=True):
        return 0


def test_physical_counter_includes_reset_preparation_and_persists_across_resets():
    node = SkillNode("test", goal=NEVER, timeout=3)
    node.policy = Action()

    def prepare(env):
        env.step(0)
        env.step(0)

    factory = subgoal_env_factory(node, "MiniGrid-Unlock-v0", ResetHook("two_steps", prepare), monitor=False)
    env = factory()
    try:
        env.reset(seed=42)
        assert physical_steps(env) == 2
        for _ in range(3):
            env.step(0)
        assert physical_steps(env) == 5
        env.reset(seed=43)
        assert physical_steps(env) == 7
    finally:
        env.close()
    result = evaluate_node(node, factory, seeds=[42, 43])
    assert result.lengths == [3, 3]
    assert result.physical_env_steps == 10


def test_historical_missing_accounting_remains_unknown():
    result = attempt_cost(dict(steps_trained=100))
    assert result["exact_env_steps"] is None
    assert result["known_learning_steps"] == 100
    assert iqm([0, 1, 2, 3, 100]) == 2


def test_cost_ledger_deduplicates_dependencies_and_preserves_censoring(tmp_path):
    path = tmp_path / "report.json"
    path.write_text(json.dumps(dict(run_id="same", physical_training_env_steps=100,
                                   evaluation_env_steps=20, heldout={"physical_env_steps": 10},
                                   steps_trained=100, wall_seconds=1)))
    trial = dict(arm="hierarchy", seed=42, task="first", solved=False, run_reports=[str(path), str(path)])
    row = trial_cost(trial)
    assert row["exact_env_steps"] == 130
    assert row["unique_attempts"] == 1
    summary = summarize([dict(trial, seed=seed) for seed in range(42, 47)], bootstrap_samples=20)
    assert summary["curves"][0]["iqm"] == 130
    assert summary["curves"][0]["censored"]
    with pytest.raises(ValueError, match="one record"):
        summarize([trial, trial])


def test_packaged_reset_maker_loads_without_training_archive(tmp_path, monkeypatch):
    import scripts.eval_a5_handoff as pilots
    monkeypatch.setattr(pilots, "TRAINING", tmp_path / "missing_archive")
    node, _ = pilots.load_pilot(42, "move_blocker", "move_blocker_pilot")
    assert node.policy is not None


def test_capped_budgets_cannot_round_up_to_an_extra_rollout():
    assert bounded_rollout_budget(600000) == 598016
    assert bounded_rollout_budget(40960, composite=True) == 40960
    with pytest.raises(ValueError, match="one complete"):
        bounded_rollout_budget(100)
