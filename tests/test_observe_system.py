"""Failure diagnostics must distinguish state repeats, cycles and execution limits."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from observe_system import episode
from src.skills.node import NEVER, Predicate, SkillNode
from src.training.node_trainer import execution_env_factory


class FixedAction:
    def __init__(self, action):
        self.action = action

    def act(self, obs, deterministic=True):
        return self.action


class Sequence:
    def __init__(self, indices):
        self.indices = iter(indices)

    def select(self, obs, mask, deterministic=True):
        return next(self.indices)


def primitive(name, action=6, timeout=1, goal=NEVER):
    return SkillNode(name, timeout=timeout, goal=goal, policy=FixedAction(action))


def run(node):
    env = execution_env_factory("MiniGrid-Unlock-v0")()
    try:
        return episode(node, env, 1)
    finally:
        env.close()


def test_one_time_wait_is_a_repeat_and_decision_limit_not_a_loop():
    wait, turn = primitive("wait"), primitive("turn", action=0)
    root = SkillNode("root", children=[wait, turn], timeout=10, max_decisions=2,
                     policy=Sequence([0, 1]))
    result = run(root)
    assert result["steps"] == 2
    assert result["state_repeats"] == 1
    assert result["first_repeat_node"] == "wait"
    assert result["loop_evidence"] is None
    assert result["label"] == result["termination_reason"] == "decision_limit"


def test_reselections_of_the_same_node_do_not_form_one_cycle():
    wait = primitive("wait")
    root = SkillNode("root", children=[wait], timeout=10, max_decisions=3,
                     policy=Sequence([0, 0, 0]))
    result = run(root)
    assert result["state_repeats"] == 3
    assert result["loop_evidence"] is None
    assert result["label"] == "decision_limit"


@pytest.mark.parametrize("action,period", [(6, 1), (0, 4)])
def test_persistent_cycle_in_final_primitive_has_evidence(action, period):
    result = run(primitive("cycling", action=action, timeout=12))
    assert not result["success"]
    assert result["label"] == "loop:cycling"
    assert result["termination_reason"] == "root_timeout"
    assert result["loop_evidence"]["period"] == period
    assert result["loop_evidence"]["complete_cycles"] >= 2


def test_cycle_evidence_is_discarded_after_handoff():
    wait, turn = primitive("wait", timeout=3), primitive("turn", action=0, timeout=3)
    root = SkillNode("root", children=[wait, turn], timeout=6, max_decisions=3,
                     policy=Sequence([0, 1]))
    result = run(root)
    assert result["first_repeat_node"] == "wait"
    assert result["loop_evidence"] is None
    assert result["label"] == "timeout:turn"
    assert result["termination_reason"] == "root_timeout"


def test_success_after_repeated_states_is_not_a_failure():
    goal = Predicate("test:step>=3", lambda sv: sv.step_count >= 3)
    result = run(primitive("wait_until_success", timeout=5, goal=goal))
    assert result["success"]
    assert result["state_repeats"] == 3
    assert result["label"] is None
    assert result["loop_evidence"] is None
    assert result["termination_reason"] == "success"


def test_no_available_children_is_reported_separately():
    child = primitive("finish", action=0,
                      goal=Predicate("test:step>=1", lambda sv: sv.step_count >= 1))
    root = SkillNode("root", children=[child], timeout=10, max_decisions=5,
                     policy=Sequence([0]))
    result = run(root)
    assert result["label"] == result["termination_reason"] == "no_child_available"


def test_environment_end_takes_precedence_over_cycle_label():
    node = primitive("wait", timeout=300)
    env = execution_env_factory("MiniGrid-Unlock-v0")()
    try:
        result = episode(node, env, 1)
    finally:
        env.close()
    assert result["steps"] == 288
    assert result["label"] == result["termination_reason"] == "env_ended"
