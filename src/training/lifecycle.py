"""Persistent v2 training, freeze and task-root publication."""
from dataclasses import dataclass
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import tempfile
import threading
import time
import uuid
import gymnasium as gym

from src.envs.subgoal_env import NO_HOOK, ResetHook
from src.skills.node import ALWAYS, Predicate, SkillNode
from src.skills.registry import NodeRegistry
from src.training.node_trainer import (load_frozen_composite, load_frozen_primitive,
                                       pooled_eval_fn, train_composite, train_primitive,
                                       execution_env_factory)
from src.training.node_trainer import bounded_rollout_budget
from src.training.run_store import policy_hash
from src.types import NodeStatus


@dataclass(frozen=True)
class TaskSpec:
    task_id: str
    name: str
    env_ids: tuple[str, ...]
    goal: Predicate
    timeout: int
    reset_hook: ResetHook = NO_HOOK
    initiation: Predicate = ALWAYS
    max_decisions: int = 12
    primitive_budget: int = 600000
    composite_budget: int = 40960
    validation_episodes: int = 50
    seed: int = 42

    def __post_init__(self):
        if not self.task_id or not self.name or not self.env_ids:
            raise ValueError("Task identity and environments must be nonempty")
        if min(self.timeout, self.max_decisions, self.primitive_budget,
               self.composite_budget, self.validation_episodes) < 1:
            raise ValueError("Task timeouts, budgets and evaluation sizes must be positive")
        for env_id in self.env_ids:
            env = gym.make(env_id)
            try:
                if self.timeout > env.unwrapped.max_steps:
                    raise ValueError("Root timeout exceeds the environment step limit")
            finally:
                env.close()

    def fingerprint(self):
        value = dict(task_id=self.task_id, name=self.name, env_ids=self.env_ids,
                     goal=self.goal.spec, initiation=self.initiation.spec, timeout=self.timeout,
                     hook=self.reset_hook.spec, max_decisions=self.max_decisions,
                     primitive_budget=self.primitive_budget, composite_budget=self.composite_budget,
                     validation_episodes=self.validation_episodes)
        value["seed"] = self.seed
        return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


class SkillLifecycle:
    def __init__(self, registry, trainer=None, validator=None, loader=None):
        self.registry = registry
        registry.root.mkdir(parents=True, exist_ok=True)
        self.path = registry.root / "lifecycle.sqlite3"
        self.trainer, self.validator, self.loader = trainer, validator, loader
        with self.connect() as db:
            db.execute("CREATE TABLE IF NOT EXISTS tasks (id TEXT PRIMARY KEY, record TEXT NOT NULL)")

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.path, timeout=30, isolation_level="IMMEDIATE")
        try:
            with db:
                yield db
        finally:
            db.close()

    def get(self, task_id):
        with self.connect() as db:
            row = db.execute("SELECT record FROM tasks WHERE id=?", (str(task_id),)).fetchone()
        return None if row is None else json.loads(row[0])

    def roots(self):
        with self.connect() as db:
            rows = db.execute("SELECT id, record FROM tasks").fetchall()
        return {key: json.loads(record)["root_id"] for key, record in rows
                if json.loads(record)["state"] == "registered"}

    def store(self, task_id, record):
        if record["state"] == "training":
            record["lease_until"] = time.time() + 60
        with self.connect() as db:
            db.execute("INSERT OR REPLACE INTO tasks VALUES (?,?)", (str(task_id), json.dumps(record)))

    def heartbeat(self, task_id, owner):
        stopped = threading.Event()

        def renew():
            while not stopped.wait(10):
                with self.connect() as db:
                    db.execute("BEGIN IMMEDIATE")
                    row = db.execute("SELECT record FROM tasks WHERE id=?", (str(task_id),)).fetchone()
                    record = json.loads(row[0])
                    if record.get("owner") != owner or record["state"] != "training":
                        return
                    record["lease_until"] = time.time() + 60
                    db.execute("UPDATE tasks SET record=? WHERE id=?", (json.dumps(record), str(task_id)))

        worker = threading.Thread(target=renew, daemon=True)
        worker.start()
        return stopped, worker

    def build(self, spec, attempt, available):
        by_id = {node.id: node for node in available}
        children = tuple(by_id[key] for key in attempt["children"])
        return SkillNode(attempt["id"], children=children, goal=spec.goal, initiation=spec.initiation,
                         env_ids=spec.env_ids, timeout=spec.timeout, max_decisions=spec.max_decisions,
                         train_hook=spec.reset_hook.spec, m=attempt["m"])

    def load(self, node, spec):
        if self.loader is not None:
            return self.loader(node, spec, self.registry)
        function = load_frozen_primitive if node.is_primitive else load_frozen_composite
        return function(node, self.registry, spec.env_ids[0], spec.reset_hook)

    def register(self, spec, record, node):
        record.update(state="registered", root_id=node.id, root_spec_hash=node.spec_hash(),
                      policy_sha256=policy_hash(node.policy))
        self.store(spec.task_id, record)

    def run(self, spec, children=(), strategy="composite_first"):
        if strategy not in ("composite_first", "primitive_first"):
            raise ValueError("Unknown growth strategy")
        if any(not node.frozen or node.policy is None for node in children):
            raise ValueError("Growth candidates require loaded frozen children")
        eligible = tuple(node for node in children if node.timeout <= spec.timeout)
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT record FROM tasks WHERE id=?", (str(spec.task_id),)).fetchone()
            record = json.loads(row[0]) if row else dict(fingerprint=spec.fingerprint(), state="declared", attempts=[])
            if record["fingerprint"] != spec.fingerprint():
                raise ValueError("Task identity already has a different specification")
            if record["state"] in ("registered", "training"):
                node = self.build(spec, record["attempts"][-1], children) if record["attempts"] else None
                if node is not None and (self.registry.node_dir(node.id) / "meta.json").exists():
                    node = self.load(node, spec)
                    record.update(state="registered", root_id=node.id,
                                  root_spec_hash=node.spec_hash(), policy_sha256=policy_hash(node.policy))
                    db.execute("INSERT OR REPLACE INTO tasks VALUES (?,?)", (str(spec.task_id), json.dumps(record)))
                    return dict(state="registered", root=node, record=record)
                if record["state"] == "registered":
                    raise FileNotFoundError("Registered root checkpoint is missing")
                if record.get("lease_until", 0) < time.time():
                    record.update(state="error", error={"type": "InterruptedRun", "message": "Training lease expired"})
                    db.execute("UPDATE tasks SET record=? WHERE id=?", (json.dumps(record), str(spec.task_id)))
                    return dict(state="error", root=None, record=record)
                return dict(state="training", root=None, record=record)
            if record["state"] in ("failed", "error"):
                return dict(state=record["state"], root=None, record=record)
            record["state"] = "training"
            record.update(owner=uuid.uuid4().hex, lease_until=time.time() + 60)
            db.execute("INSERT OR REPLACE INTO tasks VALUES (?,?)", (str(spec.task_id), json.dumps(record)))
        stopped, worker = self.heartbeat(spec.task_id, record["owner"])
        try:
            return self._train_candidates(spec, children, eligible, strategy, record)
        finally:
            stopped.set()
            worker.join(timeout=2)

    def _train_candidates(self, spec, children, eligible, strategy, record):
        kinds = ("composite", "primitive") if strategy == "composite_first" else ("primitive", "composite")
        for kind in kinds:
            if kind == "composite" and not eligible:
                continue
            selected = eligible if kind == "composite" else ()
            level = 1 + max((node.n for node in selected), default=-1)
            with self.connect() as db:
                db.execute("BEGIN IMMEDIATE")
                used = [self.registry.read_meta(name) for name in self.registry.list_nodes()]
                used.extend(dict(n=child.n, m=child.m) for child in children)
                for (serialized,) in db.execute("SELECT record FROM tasks"):
                    used.extend(json.loads(serialized)["attempts"])
                number = max((row["m"] for row in used if row.get("n") == level), default=0) + 1
                attempt = dict(id=f"{{{level},{number}}} {spec.name}_{kind}", m=number, n=level,
                               children=[node.id for node in selected], kind=kind)
                record["attempts"].append(attempt)
                db.execute("UPDATE tasks SET record=? WHERE id=?", (json.dumps(record), str(spec.task_id)))
            node = self.build(spec, attempt, children)
            budget = spec.primitive_budget if kind == "primitive" else spec.composite_budget
            try:
                if self.trainer:
                    report = self.trainer(node, spec, budget, kind)
                else:
                    function = train_primitive if kind == "primitive" else train_composite
                    bounded = bounded_rollout_budget(budget, composite=kind == "composite")
                    report, _ = function(node, spec.env_ids, spec.reset_hook, total_timesteps=bounded,
                                          seed=spec.seed, eval_every=20000 if kind == "primitive" else 512)
                    report["requested_budget"] = budget
                attempt["report"] = report
                self.store(spec.task_id, record)
                if not report["stable"] or node.status is not NodeStatus.STABLE:
                    continue
                if self.validator:
                    heldout = self.validator(node, spec)
                else:
                    options = {} if node.is_primitive else {"env_factory_fn": execution_env_factory}
                    heldout = pooled_eval_fn(node, spec.env_ids, spec.reset_hook,
                                             n_episodes=spec.validation_episodes, seed_base=20000, **options)().as_dict()
                node.meta.update(report, heldout=heldout)
                node.freeze()
                with tempfile.TemporaryDirectory(dir=self.registry.root, prefix=".lifecycle-") as temporary:
                    stage = NodeRegistry(temporary)
                    staged = stage.save(node)
                    stage.load_into(node)
                    self.registry.ensure_can_save(node)
                    os.rename(staged, self.registry.node_dir(node.id))
                self.register(spec, record, node)
                return dict(state="registered", root=node, record=record)
            except Exception as error:
                # A published checkpoint can be reconciled after a DB publication failure.
                if not (self.registry.node_dir(node.id) / "meta.json").exists():
                    record.update(state="error", error=dict(type=type(error).__name__, message=str(error)))
                    self.store(spec.task_id, record)
                raise
        record["state"] = "failed"
        self.store(spec.task_id, record)
        return dict(state="failed", root=None, record=record)


class NoveltyTrigger:
    def __init__(self, lifecycle, evidence, consecutive=5):
        if consecutive < 1:
            raise ValueError("Novelty persistence must be positive")
        self.lifecycle, self.evidence = lifecycle, evidence
        self.consecutive = consecutive
        self.streaks = {}

    def observe(self, spec, is_novel, children=()):
        self.streaks[spec.task_id] = self.streaks.get(spec.task_id, 0) + 1 if is_novel else 0
        if not self.evidence.get("accepted") or self.streaks[spec.task_id] < self.consecutive:
            return None
        return self.lifecycle.run(spec, children)
