"""Continuous root selection without task-boundary notifications."""
from collections import deque

import torch

from src.skills.executor import Executor
from src.task_detection.routing import RecognitionObserver


class StreamingTaskRouter:
    def __init__(self, router, confirmations=3, uncertain_steps=5):
        if confirmations < 1 or uncertain_steps < 1:
            raise ValueError("Streaming confirmation counts must be positive")
        self.model, self.roots = router.model, router.roots
        self.recognition_root = router.recognition_root
        self.window = deque(maxlen=router.window.maxlen)
        self.confirmations, self.uncertain_steps = confirmations, uncertain_steps
        self.observer = RecognitionObserver(self.recognition_root)
        self.executor = None
        self.task_id = self.candidate = -1
        self.streak = self.uncertain = 0
        self.last_version = -1
        self.events = []
        self.acting_executor = None

    def restart_observer(self, sv, reason):
        previous = self.task_id
        if self.executor is not None:
            self.executor.interrupt(sv)
        self.events.append(dict(version=sv.version, event=reason, previous_task=previous))
        self.executor, self.task_id = None, -1
        self.candidate, self.streak, self.uncertain = -1, 0, 0
        self.observer = RecognitionObserver(self.recognition_root)

    def step(self, obs, sv):
        if sv.version <= self.last_version:
            raise ValueError("Streaming StateView versions must increase monotonically")
        self.last_version = sv.version
        if (self.executor is not None and self.executor.finished
                and not self.roots[self.task_id].goal(sv)):
            self.restart_observer(sv, "completed_goal_no_longer_holds")
        self.window.append(torch.as_tensor(obs, dtype=torch.float32))
        prediction = self.model(torch.stack(tuple(self.window)))
        if prediction.task_id < 0:
            self.uncertain += 1
            self.candidate, self.streak = -1, 0
            if self.uncertain >= self.uncertain_steps and self.executor is not None:
                self.restart_observer(sv, "uncertain")
        else:
            self.uncertain = 0
            self.streak = self.streak + 1 if self.candidate == prediction.task_id else 1
            self.candidate = prediction.task_id
        observation_action = None
        if self.executor is None:
            observation_action = self.observer.act(obs, sv)
        ready = self.executor is not None or self.observer.ready
        if (prediction.task_id >= 0 and self.streak >= self.confirmations and ready
                and prediction.task_id != self.task_id):
            if self.executor is not None:
                self.executor.interrupt(sv)
            self.events.append(dict(version=sv.version, event="switch", previous_task=self.task_id,
                                    task_id=prediction.task_id))
            self.task_id = prediction.task_id
            self.executor = Executor(self.roots[self.task_id])
        if self.executor is not None:
            action = self.executor.act(obs, sv)
            self.acting_executor = self.executor
            if action is not None:
                return int(action)
            # A completed root keeps its identity while collecting further views.
            self.acting_executor = None
            return 1
        self.acting_executor = self.observer.executor
        return int(observation_action)

    def observe_reward(self, reward):
        if self.acting_executor is not None:
            self.acting_executor.observe_reward(reward)
