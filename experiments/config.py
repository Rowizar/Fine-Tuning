"""Все гиперпараметры — здесь, как dataclass'ы. Никаких магических чисел в функциях."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Фиксированный порядок классов. Index ↔ label — общий контракт для train, eval, ONNX и app.
# Имена папок в data/raw/ — английские (на Windows кириллица в путях иногда глючит).
# Подписи для UI берём из CLASS_LABELS_RU.
CLASS_NAMES: tuple[str, ...] = ("books", "shoes", "cups")
CLASS_LABELS_RU: dict[str, str] = {"books": "книги", "shoes": "обувь", "cups": "чашки"}

FreezeStrategy = Literal["none", "linear_probe", "last_block", "discriminative"]
OptimizerName = Literal["adamw", "sgd"]


@dataclass(frozen=True)
class DataConfig:
    raw_dir: Path = PROJECT_ROOT / "data" / "raw"
    processed_dir: Path = PROJECT_ROOT / "data" / "processed"
    class_names: tuple[str, ...] = CLASS_NAMES
    val_size: float = 0.15
    test_size: float = 0.15
    image_size: int = 224


@dataclass(frozen=True)
class ModelConfig:
    name: str = "convnext_tiny"
    pretrained: bool = True
    num_classes: int = len(CLASS_NAMES)
    freeze_strategy: FreezeStrategy = "linear_probe"


@dataclass(frozen=True)
class TrainConfig:
    seed: int = 42
    epochs: int = 5
    batch_size: int = 32
    num_workers: int = 4
    lr: float = 1e-3
    backbone_lr_ratio: float = 0.1
    weight_decay: float = 1e-4
    optimizer: OptimizerName = "adamw"
    device: str = "cuda"
    artifacts_dir: Path = PROJECT_ROOT / "experiments" / "artifacts"


@dataclass(frozen=True)
class ExportConfig:
    opset_version: int = 17
    onnx_dynamic_batch: bool = True
    sanity_check_atol: float = 1e-4
    onnx_path: Path = PROJECT_ROOT / "app" / "model.onnx"
