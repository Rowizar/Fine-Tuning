"""Фабрика timm-моделей, замена головы и стратегии freeze/unfreeze.

Стратегии freeze/unfreeze — с явным обоснованием для каждой:

- `linear_probe` — заморожено всё, кроме головы. Это бейзлайн: если фичи
  ImageNet уже разделяют наши классы, голова с парой тысяч параметров
  обучится за минуты и даст «потолок» переноса без дообучения.
- `last_block` — голова + последний этап backbone. Компромисс: backbone
  немного адаптируется к нашему домену, но число обучаемых параметров
  достаточно мало, чтобы не переобучиться на ~100 картинках/класс.
- `discriminative` — учим всё, но с разным LR: backbone в 10 раз медленнее
  головы. Используется, когда есть подозрение, что фичи ImageNet надо
  слегка «подвинуть» под наш домен.
- `none` — всё обучаемо с одним LR. На маленьком датасете обычно
  переобучается; нужен для контроля.
"""
from __future__ import annotations

import timm
import torch
from torch import nn

from experiments.config import FreezeStrategy, ModelConfig, OptimizerName
from experiments.utils import get_logger

log = get_logger(__name__)


def build_model(cfg: ModelConfig) -> nn.Module:
    """timm.create_model с заменой головы на num_classes и применением freeze-стратегии."""
    model = timm.create_model(
        cfg.name,
        pretrained=cfg.pretrained,
        num_classes=cfg.num_classes,
    )
    apply_freeze_strategy(model, cfg.freeze_strategy)
    return model


def get_classifier_module(model: nn.Module) -> nn.Module:
    """У timm-моделей унифицированный доступ к голове."""
    return model.get_classifier()


def apply_freeze_strategy(model: nn.Module, strategy: FreezeStrategy) -> None:
    if strategy in ("none", "discriminative"):
        for p in model.parameters():
            p.requires_grad = True
        return

    if strategy == "linear_probe":
        for p in model.parameters():
            p.requires_grad = False
        for p in get_classifier_module(model).parameters():
            p.requires_grad = True
        return

    if strategy == "last_block":
        for p in model.parameters():
            p.requires_grad = False
        for p in get_classifier_module(model).parameters():
            p.requires_grad = True
        # ConvNeXt → model.stages[-1]; ViT → последний model.blocks[-1] + norm.
        if hasattr(model, "stages"):
            for p in model.stages[-1].parameters():
                p.requires_grad = True
        elif hasattr(model, "blocks"):
            for p in model.blocks[-1].parameters():
                p.requires_grad = True
            if hasattr(model, "norm"):
                for p in model.norm.parameters():
                    p.requires_grad = True
        else:
            log.warning(
                "Не знаю, как разморозить последний блок у %s — учится только голова",
                type(model).__name__,
            )
        return

    raise ValueError(f"Неизвестная freeze-стратегия: {strategy}")


def build_optimizer(
    model: nn.Module,
    lr: float,
    weight_decay: float,
    optimizer_name: OptimizerName,
    freeze_strategy: FreezeStrategy,
    backbone_lr_ratio: float = 0.1,
) -> torch.optim.Optimizer:
    """Создаёт оптимизатор. Для `discriminative` — две группы параметров с разным LR."""
    if freeze_strategy == "discriminative":
        head = get_classifier_module(model)
        head_param_ids = {id(p) for p in head.parameters()}
        backbone_params = [
            p for p in model.parameters()
            if id(p) not in head_param_ids and p.requires_grad
        ]
        head_params = [p for p in head.parameters() if p.requires_grad]
        param_groups = [
            {"params": backbone_params, "lr": lr * backbone_lr_ratio},
            {"params": head_params, "lr": lr},
        ]
    else:
        param_groups = [{
            "params": [p for p in model.parameters() if p.requires_grad],
            "lr": lr,
        }]

    if optimizer_name == "adamw":
        return torch.optim.AdamW(param_groups, weight_decay=weight_decay)
    if optimizer_name == "sgd":
        return torch.optim.SGD(param_groups, momentum=0.9, weight_decay=weight_decay)
    raise ValueError(f"Неизвестный оптимизатор: {optimizer_name}")


def count_trainable(model: nn.Module) -> tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return trainable, total
