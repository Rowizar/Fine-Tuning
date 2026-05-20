"""Воспроизводимость, логирование, выбор девайса."""
from __future__ import annotations

import logging
import random

import numpy as np
import torch


def set_seed(seed: int) -> torch.Generator:
    """Фиксирует все генераторы: python `random`, numpy, torch (CPU+CUDA).

    Возвращает torch.Generator с фиксированным seed — его нужно передать в
    DataLoader через параметр `generator=...`, чтобы шаффл тоже стал детерминированным.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    gen = torch.Generator()
    gen.manual_seed(seed)
    return gen


def seed_worker(worker_id: int) -> None:
    """worker_init_fn для DataLoader: фиксирует seed внутри каждого воркера."""
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def get_logger(name: str = "experiments") -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        handler = logging.StreamHandler()
        handler.setFormatter(
            logging.Formatter(
                "%(asctime)s | %(levelname)s | %(name)s | %(message)s",
                datefmt="%Y-%m-%d %H:%M:%S",
            )
        )
        logger.addHandler(handler)
    return logger


def resolve_device(requested: str) -> torch.device:
    """Если запрошена `cuda`, но её нет — откатываемся на CPU и предупреждаем."""
    log = get_logger()
    if requested.startswith("cuda") and not torch.cuda.is_available():
        log.warning("CUDA недоступна, переключаюсь на CPU")
        return torch.device("cpu")
    return torch.device(requested)
