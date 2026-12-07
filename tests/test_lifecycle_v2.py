from dataclasses import replace
import json
import threading

import pytest
import torch

from src.skills.node import NEVER, SkillNode
from src.skills.registry import NodeRegistry, SpecMismatch
from src.training.lifecycle import NoveltyTrigger, SkillLifecycle, TaskSpec
from src.types import NodeStatus


class Policy(torch.nn.Linear):
    def __init__(self):
        super().__init__(147, 7)


def spec():
    return TaskSpec("test", "test_task", ("MiniGrid-Unlock-v0",), NEVER, 10)


def loader(node, task, registry):
    node.policy = Policy()
    return registry.load_into(node)


def validator(node, task):
    return dict(n_episodes=1, success_rate=1.0)


def success(node, task, budget, kind):
    node.policy = Policy()
    node.status = NodeStatus.STABLE
    return dict(stable=True, steps_trained=budget)


def lifecycle(tmp_path, trainer=success):
    return SkillLifecycle(NodeRegistry(tmp_path), trainer=trainer, validator=validator, loader=loader)


def child():
    node = SkillNode("{0,1} child", goal=NEVER, timeout=2)
    node.policy = Policy()
    node.status = NodeStatus.STABLE
    node.freeze()
    return node


def test_registered_task_is_idempotent_and_persistent(tmp_path):
    calls = []

    def train(*args):
        calls.append(args[3])
        return success(*args)

    service = lifecycle(tmp_path, train)
    first = service.run(spec())
    second = lifecycle(tmp_path, train).run(spec())
    assert calls == ["primitive"]
    assert first["root"].id == second["root"].id
    assert second["root"].frozen
    assert service.roots() == {"test": first["root"].id}
    with pytest.raises(ValueError, match="different specification"):
        service.run(replace(spec(), timeout=11))


def test_budget_failure_never_publishes_and_is_not_retrained(tmp_path):
    budgets = []

    def fail(node, task, budget, kind):
        budgets.append(budget)
        return dict(stable=False)

    service = lifecycle(tmp_path, fail)
    assert service.run(spec(), [child()])["state"] == "failed"
    assert service.run(spec(), [child()])["state"] == "failed"
    assert budgets == [40960, 600000]
    assert service.roots() == {}
    assert service.registry.list_nodes() == []


def test_checkpoint_publication_recovers_without_retraining(tmp_path, monkeypatch):
    calls = []

    def train(*args):
        calls.append(1)
        return success(*args)

    service = lifecycle(tmp_path, train)
    monkeypatch.setattr(service, "register", lambda *args: (_ for _ in ()).throw(RuntimeError("crash")))
    with pytest.raises(RuntimeError, match="crash"):
        service.run(spec())
    recovered = lifecycle(tmp_path, train).run(spec())
    assert recovered["state"] == "registered"
    assert calls == [1]


def test_corrupted_registered_checkpoint_is_an_error(tmp_path):
    service = lifecycle(tmp_path)
    result = service.run(spec())
    (service.registry.node_dir(result["root"].id) / "policy_state_dict.pt").unlink()
    with pytest.raises(FileNotFoundError):
        service.run(spec())


def test_changed_child_weights_are_rejected_on_reload(tmp_path):
    service = lifecycle(tmp_path)
    node = child()
    service.run(spec(), [node])
    with torch.no_grad():
        node.policy.weight.add_(1)
    with pytest.raises(SpecMismatch, match="other weights"):
        service.run(spec(), [node])


def test_duplicate_notification_during_training_does_not_start_another_run(tmp_path):
    started, release = threading.Event(), threading.Event()
    errors = []

    def train(*args):
        started.set()
        assert release.wait(5)
        return success(*args)

    service = lifecycle(tmp_path, train)

    def first():
        try:
            service.run(spec())
        except Exception as error:
            errors.append(error)

    worker = threading.Thread(target=first)
    worker.start()
    assert started.wait(5)
    try:
        assert lifecycle(tmp_path, train).run(spec())["state"] == "training"
    finally:
        release.set()
        worker.join(5)
    assert not errors
    assert service.get("test")["state"] == "registered"


def test_expired_incomplete_run_becomes_a_recorded_error(tmp_path):
    service = lifecycle(tmp_path)
    record = dict(fingerprint=spec().fingerprint(), state="training", attempts=[], lease_until=0)
    with service.connect() as db:
        db.execute("INSERT INTO tasks VALUES (?,?)", ("test", json.dumps(record)))
    assert service.run(spec())["state"] == "error"
    assert service.get("test")["error"]["type"] == "InterruptedRun"


def test_novelty_requires_persistence_and_accepted_evidence(tmp_path):
    service = lifecycle(tmp_path)
    disabled = NoveltyTrigger(service, {"accepted": False}, consecutive=2)
    assert disabled.observe(spec(), True) is None
    assert disabled.observe(spec(), True) is None
    assert service.roots() == {}
    enabled = NoveltyTrigger(service, {"accepted": True}, consecutive=2)
    assert enabled.observe(spec(), True) is None
    assert enabled.observe(spec(), False) is None
    assert enabled.observe(spec(), True) is None
    assert enabled.observe(spec(), True)["state"] == "registered"
