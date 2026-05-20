"""Тонкая обёртка над `experiments.data` для инференса в Gradio.

КРИТИЧЕСКИ ВАЖНО: единственный источник правды для трансформов инференса —
`experiments.data.build_eval_transform`. Здесь мы лишь импортируем его,
никакой копипасты — препроцессинг в train и в приложении обязан совпадать,
иначе модель «промахивается» на инференсе.
"""
from __future__ import annotations

import sys
from pathlib import Path

# Чтобы импорт `experiments.*` работал при запуске app/app.py из любой CWD.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from PIL import Image

from experiments.config import CLASS_LABELS_RU, CLASS_NAMES  # noqa: E402
from experiments.data import build_eval_transform  # noqa: E402

_EVAL_TRANSFORM = build_eval_transform(image_size=224)

CLASSES: tuple[str, ...] = CLASS_NAMES
# Подписи для UI: индекс модели → русское имя класса.
CLASSES_DISPLAY: tuple[str, ...] = tuple(CLASS_LABELS_RU[name] for name in CLASS_NAMES)


def preprocess_image(img: Image.Image) -> np.ndarray:
    """PIL.Image → float32 ndarray формы (1, 3, 224, 224) для ONNX-инференса."""
    img = img.convert("RGB")
    tensor = _EVAL_TRANSFORM(img)  # CHW, float32
    return tensor.unsqueeze(0).numpy().astype(np.float32)
