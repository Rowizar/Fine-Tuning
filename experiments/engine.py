"""Train/val циклы и подсчёт метрик."""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.utils.data import DataLoader


@dataclass
class EpochStats:
    loss: float
    accuracy: float


def _step(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer | None,
    device: torch.device,
) -> EpochStats:
    is_train = optimizer is not None
    model.train(is_train)

    total_loss = 0.0
    correct = 0
    total = 0
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        with torch.set_grad_enabled(is_train):
            logits = model(x)
            loss = criterion(logits, y)

        if is_train:
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        total_loss += loss.item() * x.size(0)
        correct += (logits.argmax(dim=1) == y).sum().item()
        total += x.size(0)

    return EpochStats(loss=total_loss / total, accuracy=correct / total)


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> EpochStats:
    return _step(model, loader, criterion, optimizer, device)


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> EpochStats:
    return _step(model, loader, criterion, None, device)


@torch.no_grad()
def predict(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Возвращает (y_true, y_pred) на всём loader'е — для confusion matrix и пр."""
    model.eval()
    ys: list[torch.Tensor] = []
    ps: list[torch.Tensor] = []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        logits = model(x)
        ps.append(logits.argmax(dim=1).cpu())
        ys.append(y)
    return torch.cat(ys), torch.cat(ps)
