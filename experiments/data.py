"""Dataset, DataLoader, аугментации, единый препроцессинг train + app.

Препроцессинг для val/test/инференса определён **здесь**, в `build_eval_transform`,
и обязан импортироваться в `app/preprocess.py` как есть — без копипасты.
"""
from __future__ import annotations

import random as _random
from pathlib import Path
from typing import Callable

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from experiments.config import DataConfig, TrainConfig
from experiments.utils import seed_worker

# Обе наши целевые модели (convnext_tiny, vit_small_patch16_224) в timm обучались
# с ImageNet-нормировкой. Если поменяешь модель — проверь её default_cfg.
IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)


def build_eval_transform(image_size: int = 224) -> transforms.Compose:
    """Препроцессинг БЕЗ аугментаций. Используется на val, test и в app.

    Это единственный источник правды для инференса — `app/preprocess.py`
    импортирует именно эту функцию.
    """
    resize_to = int(round(image_size * 256 / 224))
    return transforms.Compose([
        transforms.Resize(resize_to),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def build_train_transform(image_size: int = 224) -> transforms.Compose:
    """С аугментациями. Только train-сплит."""
    return transforms.Compose([
        transforms.RandomResizedCrop(image_size, scale=(0.7, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


class ImageFolderDataset(Dataset):
    """Простой датасет: PIL.Image -> transform -> (Tensor, int).

    Не используем torchvision.datasets.ImageFolder, чтобы:
    - явно зафиксировать порядок классов через CLASS_NAMES,
    - корректно работать с кириллическими именами папок на Windows.
    """

    def __init__(
        self,
        samples: list[tuple[Path, int]],
        transform: Callable[[Image.Image], torch.Tensor],
    ) -> None:
        self.samples = samples
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        path, label = self.samples[idx]
        with Image.open(path) as img:
            img = img.convert("RGB")
            return self.transform(img), label


_IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def scan_class_folders(raw_dir: Path, class_names: tuple[str, ...]) -> list[tuple[Path, int]]:
    """Сканирует data/raw/<class>/*.{jpg,png,...} в порядке class_names."""
    samples: list[tuple[Path, int]] = []
    for label, name in enumerate(class_names):
        cls_dir = raw_dir / name
        if not cls_dir.is_dir():
            raise FileNotFoundError(f"Ожидаю папку класса: {cls_dir}")
        for p in sorted(cls_dir.iterdir()):
            if p.suffix.lower() in _IMG_EXTS and p.is_file():
                samples.append((p, label))
    if not samples:
        raise RuntimeError(
            f"Не найдено ни одного изображения под {raw_dir}. "
            f"Положи фото в подпапки {list(class_names)}."
        )
    return samples


def stratified_split(
    samples: list[tuple[Path, int]],
    val_size: float,
    test_size: float,
    seed: int,
) -> tuple[list[tuple[Path, int]], list[tuple[Path, int]], list[tuple[Path, int]]]:
    """Стратифицированный split по классу с фиксированным seed."""
    by_class: dict[int, list[tuple[Path, int]]] = {}
    for p, y in samples:
        by_class.setdefault(y, []).append((p, y))

    rng = _random.Random(seed)
    train: list[tuple[Path, int]] = []
    val: list[tuple[Path, int]] = []
    test: list[tuple[Path, int]] = []
    for items in by_class.values():
        items = items.copy()
        rng.shuffle(items)
        n = len(items)
        n_test = int(round(n * test_size))
        n_val = int(round(n * val_size))
        test += items[:n_test]
        val += items[n_test:n_test + n_val]
        train += items[n_test + n_val:]
    return train, val, test


def make_dataloaders(
    data_cfg: DataConfig,
    train_cfg: TrainConfig,
    generator: torch.Generator,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    samples = scan_class_folders(data_cfg.raw_dir, data_cfg.class_names)
    train_s, val_s, test_s = stratified_split(
        samples, data_cfg.val_size, data_cfg.test_size, train_cfg.seed
    )
    train_ds = ImageFolderDataset(train_s, build_train_transform(data_cfg.image_size))
    val_ds = ImageFolderDataset(val_s, build_eval_transform(data_cfg.image_size))
    test_ds = ImageFolderDataset(test_s, build_eval_transform(data_cfg.image_size))

    common = dict(
        batch_size=train_cfg.batch_size,
        num_workers=train_cfg.num_workers,
        pin_memory=True,
        worker_init_fn=seed_worker,
        generator=generator,
    )
    return (
        DataLoader(train_ds, shuffle=True, **common),
        DataLoader(val_ds, shuffle=False, **common),
        DataLoader(test_ds, shuffle=False, **common),
    )
