"""Route each episode's normalized observation stream to a frozen skill root."""
from collections import deque

import torch

from src.skills.executor import Executor
from src.skills.state import build_state_view
from src.task_detection.gru_identifier import GRUTaskIdentifier


class RecognitionObserver:
    """Use one task-independent frozen skill, then rotate to collect observations."""

    EXECUTION_VERSION = 2

    def __init__(self, root=None):
        if root is not None and (not root.frozen or root.policy is None):
            raise ValueError("The recognition observer needs a loaded frozen root")
        self.executor = Executor(root) if root is not None else None

    @property
    def ready(self):
        return self.executor is None or self.executor.finished

    def act(self, obs, sv):
        action = None if self.executor is None else self.executor.act(obs, sv)
        return 1 if action is None else action

    def observe_reward(self, reward=0.0):
        if self.executor is not None:
            self.executor.observe_reward(reward)


class TaskRouter:
    def __init__(self, model, roots, seq_len, *, min_observations=1, confirmation_steps=1,
                 recognition_root=None):
        if seq_len < 1 or set(roots) != set(range(model.num_tasks)):
            raise ValueError("Expected a positive window and a root for every classifier output")
        if any(not root.frozen or root.policy is None for root in roots.values()):
            raise ValueError("Each task needs a loaded frozen root")
        if min_observations < 1 or confirmation_steps < 1:
            raise ValueError("Recognition observation and confirmation counts must be positive")
        self.model = model
        self.roots = dict(roots)
        self.window = deque(maxlen=seq_len)
        self.min_observations = min_observations
        self.confirmation_steps = confirmation_steps
        self.recognition_root = recognition_root

    def run_episode(self, env, seed, task_goal=None):
        """
        One routed episode. `root_goal_reached` is the SELECTED root's own goal: if the classifier
        picks an easier task, it can be True while the episode's real task is unsolved. `task_success`
        scores the real task and exists only when the caller (an evaluation, never live use) passes
        that task's `task_goal` predicate; otherwise it is None.
        """
        self.window.clear()
        obs, _ = env.reset(seed=seed)
        executor = None
        steps = 0
        root = None
        recognition_steps = None
        observations = 0
        candidate = -1
        confirmations = 0
        observer = RecognitionObserver(self.recognition_root)
        ended = False
        task_reached_before_selection = None
        observer_goal_reached = None
        while True:
            sv = build_state_view(env, steps)
            observation_action = 1
            if executor is None:
                observation_action = observer.act(obs, sv)
                self.window.append(torch.as_tensor(obs, dtype=torch.float32))
                prediction = self.model(torch.stack(tuple(self.window)))
                observations += 1
                if (prediction.task_id >= 0 and observations >= self.min_observations
                        and observer.ready):
                    confirmations = confirmations + 1 if candidate == prediction.task_id else 1
                    candidate = prediction.task_id
                else:
                    candidate = -1
                    confirmations = 0
                if confirmations >= self.confirmation_steps:
                    root = self.roots[prediction.task_id]
                    executor = Executor(root)
                    recognition_steps = steps
                    observer_goal_reached = (None if self.recognition_root is None
                                             else bool(self.recognition_root.goal(sv)))
                    task_reached_before_selection = None if task_goal is None else bool(task_goal(sv))
            if ended:
                break
            action = observation_action if executor is None else executor.act(obs, sv)
            if action is None:
                break
            obs, reward, terminated, truncated, _ = env.step(action)
            steps += 1
            if executor is not None:
                executor.observe_reward(reward)
            else:
                observer.observe_reward(0.0)
            ended = terminated or truncated
        sv = build_state_view(env, steps)
        if root is None and task_goal is not None:
            task_reached_before_selection = bool(task_goal(sv))
        if root is None and self.recognition_root is not None:
            observer_goal_reached = bool(self.recognition_root.goal(sv))
        selected_task = prediction.task_id if root is not None else -1
        return dict(task_id=selected_task, predicted_task=selected_task,
                    confidence=prediction.confidence,
                    root=root.id if root else None, selected_root=root.id if root else None,
                    steps=steps,
                    recognition_steps=recognition_steps,
                    root_execution_steps=0 if recognition_steps is None else steps - recognition_steps,
                    task_reached_before_selection=task_reached_before_selection,
                    observer_goal_reached=observer_goal_reached,
                    root_goal_reached=bool(root and root.goal(sv)),
                    task_success=None if task_goal is None else bool(task_goal(sv)),
                    trace=executor.trace_dicts() if executor else [])


def load_router(path, root_for_name):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    version = checkpoint.get("observation_execution_version")
    if version is not None and version != RecognitionObserver.EXECUTION_VERSION:
        raise ValueError("Observation execution version differs from the checkpoint")
    names = checkpoint["task_names"]
    if len(set(names)) != len(names) or len(names) != checkpoint["num_tasks"] or checkpoint["obs_dim"] != 147:
        raise ValueError("Incompatible task labels or observation dimensions")
    calibration = checkpoint.get("calibration", {})
    model = GRUTaskIdentifier(obs_dim=147, hidden_size=checkpoint["hidden_size"], num_tasks=len(names),
                              temperature=calibration.get("temperature", 1.0),
                              confidence_threshold=calibration.get("threshold"))
    model.load_state_dict(checkpoint["model_state_dict"])
    policy = checkpoint.get("routing", {})
    observation_policy = policy.get("observation_policy", "rotate_right")
    if observation_policy not in ("rotate_right", "common_unlock"):
        raise ValueError("Unsupported recognition observation policy")
    roots = {i: root_for_name(name) for i, name in enumerate(names)}
    recognition_root = None
    if observation_policy == "common_unlock":
        if "unlock" not in names:
            raise ValueError("The common-unlock observer needs an unlock root")
        recognition_root = roots[names.index("unlock")]
        pinned = checkpoint.get("observer")
        if pinned:
            from src.training.run_store import policy_hash
            if pinned != {"id": recognition_root.id, "policy_sha256": policy_hash(recognition_root.policy)}:
                raise ValueError("Recognition observer differs from the training checkpoint")
    return TaskRouter(model.eval(), roots,
                      checkpoint["seq_len"],
                      min_observations=policy.get("min_observations", 1),
                      confirmation_steps=policy.get("confirmation_steps", 1),
                      recognition_root=recognition_root)
