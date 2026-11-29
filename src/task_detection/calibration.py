"""Validation-only temperature scaling and selective classification metrics."""
import torch
from torch.nn import functional as F


def fit_temperature(logits, labels):
    logits, labels = logits.detach(), labels.detach()
    log_temperature = torch.zeros((), requires_grad=True)
    optimizer = torch.optim.Adam([log_temperature], lr=0.05)
    best_loss, best = float("inf"), 1.0
    for _ in range(200):
        optimizer.zero_grad()
        temperature = log_temperature.exp()
        loss = F.cross_entropy(logits / temperature, labels)
        if loss.item() < best_loss:
            best_loss, best = loss.item(), temperature.item()
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            log_temperature.clamp_(-3, 3)
    return best


def selective_metrics(logits, labels, temperature=1.0, threshold=0.6):
    probs = (logits / temperature).softmax(-1)
    confidence, predicted = probs.max(-1)
    correct = predicted == labels
    accepted = confidence >= threshold
    ece = 0.0
    for index in range(10):
        selected = (confidence > index / 10) & (confidence <= (index + 1) / 10)
        if selected.any():
            ece += float(selected.float().mean() * abs(correct[selected].float().mean() - confidence[selected].mean()))
    return dict(accuracy=float(correct.float().mean()), coverage=float(accepted.float().mean()),
                accepted_error=float((~correct[accepted]).float().mean()) if accepted.any() else None,
                ece=ece, n=int(labels.numel()))


def choose_threshold(logits, labels, temperature):
    choices = []
    for index in range(10):
        threshold = round(0.50 + index * 0.05, 2)
        metrics = selective_metrics(logits, labels, temperature, threshold)
        if metrics["accepted_error"] is not None and metrics["accepted_error"] <= 0.05:
            choices.append(dict(threshold=threshold, **metrics))
    return max(choices, key=lambda row: (row["coverage"], -row["threshold"])) if choices else None
