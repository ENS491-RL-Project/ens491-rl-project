"""Route each episode's normalized observation stream to a frozen skill root."""
from collections import deque

import torch

from src.skills.executor import Executor
from src.skills.state import build_state_view
from src.task_detection.gru_identifier import GRUTaskIdentifier


class TaskRouter:
    def __init__(self, model, roots, seq_len, *, min_observations=1, confirmation_steps=1):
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
        while True:
            sv = build_state_view(env, steps)
            if executor is None:
                self.window.append(torch.as_tensor(obs, dtype=torch.float32))
                prediction = self.model(torch.stack(tuple(self.window)))
                observations += 1
                if prediction.task_id >= 0 and observations >= self.min_observations:
                    confirmations = confirmations + 1 if candidate == prediction.task_id else 1
                    candidate = prediction.task_id
                else:
                    candidate = -1
                    confirmations = 0
                if confirmations >= self.confirmation_steps:
                    root = self.roots[prediction.task_id]
                    executor = Executor(root)
                    recognition_steps = steps
            # Look around until the classifier reaches its confidence threshold.
            action = 1 if executor is None else executor.act(obs, sv)
            if action is None:
                break
            obs, reward, terminated, truncated, _ = env.step(action)
            steps += 1
            if executor is not None:
                executor.observe_reward(reward)
            if terminated or truncated:
                break
        sv = build_state_view(env, steps)
        selected_task = prediction.task_id if root is not None else -1
        return dict(task_id=selected_task, predicted_task=selected_task,
                    confidence=prediction.confidence,
                    root=root.id if root else None, selected_root=root.id if root else None,
                    steps=steps,
                    recognition_steps=recognition_steps,
                    root_goal_reached=bool(root and root.goal(sv)),
                    task_success=None if task_goal is None else bool(task_goal(sv)),
                    trace=executor.trace_dicts() if executor else [])


def load_router(path, root_for_name):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    names = checkpoint["task_names"]
    if len(set(names)) != len(names) or len(names) != checkpoint["num_tasks"] or checkpoint["obs_dim"] != 147:
        raise ValueError("Incompatible task labels or observation dimensions")
    model = GRUTaskIdentifier(obs_dim=147, hidden_size=checkpoint["hidden_size"], num_tasks=len(names))
    model.load_state_dict(checkpoint["model_state_dict"])
    policy = checkpoint.get("routing", {})
    if policy.get("observation_policy", "rotate_right") != "rotate_right":
        raise ValueError("Unsupported recognition observation policy")
    return TaskRouter(model.eval(), {i: root_for_name(name) for i, name in enumerate(names)},
                      checkpoint["seq_len"],
                      min_observations=policy.get("min_observations", 1),
                      confirmation_steps=policy.get("confirmation_steps", 1))
