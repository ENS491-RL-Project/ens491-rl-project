"""Frozen reconstruction-based novelty models used by lifecycle triggering."""
import torch

from src.task_detection.autoencoder import AutoencoderModule


class NoveltyDetector:
    def __init__(self, models):
        if not models:
            raise ValueError("At least one calibrated AE is required")
        self.models = tuple(models)
        for model in self.models:
            model.eval()
            for parameter in model.parameters():
                parameter.requires_grad_(False)

    @classmethod
    def load(cls, path):
        saved = torch.load(path, map_location="cpu", weights_only=True)
        models = []
        for record in saved.values():
            model = AutoencoderModule(threshold=record["threshold"])
            model.load_state_dict(record["state_dict"])
            models.append(model)
        return cls(models)

    def score(self, obs):
        with torch.inference_mode():
            return min(model(obs).reconstruction_error / max(model.threshold, 1e-12) for model in self.models)

    def step(self, obs, trigger, task, children=()):
        score = self.score(obs)
        result = trigger.observe(task, score > 1, children)
        return dict(score=score, novel=score > 1, lifecycle=result)
