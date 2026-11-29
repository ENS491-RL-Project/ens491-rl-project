from types import SimpleNamespace

import numpy as np
import pytest
import torch

from scripts.train_gru_task import limit_replay
from src.skills.node import NEVER, Predicate, SkillNode
from src.skills.state import StateView
from src.task_detection.calibration import choose_threshold, fit_temperature, selective_metrics
from src.task_detection.routing import RecognitionObserver, TaskRouter
from src.task_detection.streaming import StreamingTaskRouter
from src.types import NodeStatus


class Action:
    def act(self, obs, deterministic=True):
        return 0


def root(name, timeout=100):
    node = SkillNode(name, timeout=timeout, goal=NEVER)
    node.status = NodeStatus.FROZEN
    node.policy = Action()
    return node


def test_replay_samples_only_training_indices_and_retains_new_task():
    episodes = [dict(label=label) for label in range(3) for _ in range(10)]
    training = [i for i in range(30) if i % 10 < 8]
    first = limit_replay(episodes, training, 2, 3, 42)
    assert first == limit_replay(episodes, training, 2, 3, 42)
    assert set(first) <= set(training)
    assert [sum(episodes[i]["label"] == label for i in first) for label in range(3)] == [3, 3, 8]


def test_temperature_improves_overconfident_cross_entropy():
    logits = torch.tensor([[12., 0.], [12., 0.], [12., 0.], [12., 0.]])
    labels = torch.tensor([0, 0, 0, 1])
    temperature = fit_temperature(logits, labels)
    assert temperature > 1
    before = torch.nn.functional.cross_entropy(logits, labels)
    after = torch.nn.functional.cross_entropy(logits / temperature, labels)
    assert after < before
    selected = choose_threshold(logits, labels, temperature)
    assert selected is None


def test_observer_advances_primitive_timeout():
    observer = RecognitionObserver(root("observer", timeout=2))
    for step in range(2):
        observer.act(np.zeros(147), StateView(version=step))
        observer.observe_reward()
    observer.act(np.zeros(147), StateView(version=2))
    assert observer.ready


def test_stream_switches_after_three_predictions_and_interrupts_old_stack():
    class Model:
        num_tasks = 2
        task = 0

        def __call__(self, obs):
            return SimpleNamespace(task_id=self.task, confidence=1.)

    model = Model()
    controller = StreamingTaskRouter(TaskRouter(model, {0: root("a"), 1: root("b")}, 20))
    for step in range(3):
        controller.step(np.zeros(147), StateView(version=step))
        controller.observe_reward(0)
    assert controller.task_id == 0
    previous = controller.executor
    model.task = 1
    for step in range(3, 6):
        controller.step(np.zeros(147), StateView(version=step))
        controller.observe_reward(0)
    assert controller.task_id == 1
    assert previous.finished
    assert previous.trace[-1].outcome == "interrupted"
    assert len(controller.window) == 6
    with pytest.raises(ValueError, match="monotonically"):
        controller.step(np.zeros(147), StateView(version=0))


def test_stream_restarts_observation_when_completed_goal_no_longer_holds():
    class Model:
        num_tasks = 1

        def __call__(self, obs):
            return SimpleNamespace(task_id=0, confidence=1.)

    node = root("known")
    node.goal = Predicate("flag", lambda state: state.extra.get("flag", False))
    controller = StreamingTaskRouter(TaskRouter(Model(), {0: node}, 20,
                                               recognition_root=None))
    for step in range(3):
        controller.step(np.zeros(147), StateView(version=step, extra={"flag": True}))
        controller.observe_reward(0)
    assert controller.executor.finished
    controller.step(np.zeros(147), StateView(version=3, extra={"flag": False}))
    assert controller.task_id == -1
    assert controller.events[-1]["event"] == "completed_goal_no_longer_holds"


def test_calibration_checkpoint_preserves_probabilities_and_observer_pin(tmp_path):
    from src.task_detection.gru_identifier import GRUTaskIdentifier
    from src.task_detection.routing import load_router
    from src.training.run_store import policy_hash
    node = root("unlock")
    node.policy = torch.nn.Linear(147, 7)
    model = GRUTaskIdentifier(num_tasks=2, temperature=2.5, confidence_threshold=0.8)
    with torch.no_grad():
        model.head.weight.zero_()
        model.head.bias.copy_(torch.tensor([2., -2.]))
    path = tmp_path / "model.pt"
    torch.save(dict(model_state_dict=model.state_dict(), num_tasks=2, task_names=["unlock", "doorkey"],
                    hidden_size=64, obs_dim=147, seq_len=20,
                    observation_execution_version=2,
                    observer=dict(id=node.id, policy_sha256=policy_hash(node.policy)),
                    routing=dict(observation_policy="common_unlock"),
                    calibration=dict(temperature=2.5, threshold=0.8)), path)
    other = root("doorkey")
    provider = lambda name: node if name == "unlock" else other
    loaded = load_router(path, provider)
    sequence = torch.zeros(20, 147)
    torch.testing.assert_close(model(sequence).all_probs, loaded.model(sequence).all_probs)
    with torch.no_grad():
        node.policy.weight.add_(1)
    with pytest.raises(ValueError, match="observer differs"):
        load_router(path, provider)


def test_five_uncertain_predictions_return_to_observation():
    class Model:
        num_tasks = 1
        task = 0

        def __call__(self, obs):
            return SimpleNamespace(task_id=self.task, confidence=0.9 if self.task >= 0 else 0.2)

    model = Model()
    controller = StreamingTaskRouter(TaskRouter(model, {0: root("known")}, 20))
    for step in range(3):
        controller.step(np.zeros(147), StateView(version=step))
        controller.observe_reward(0)
    previous = controller.executor
    model.task = -1
    for step in range(3, 8):
        controller.step(np.zeros(147), StateView(version=step))
        controller.observe_reward(0)
    assert controller.task_id == -1
    assert previous.finished
    assert controller.events[-1]["event"] == "uncertain"
