"""Экспорт обученной модели в ONNX для CPU + sanity-check логитов.

После экспорта обязательно проверяем, что онлайн-инференс через onnxruntime
даёт те же логиты, что PyTorch (atol ~1e-4). Иначе экспорт считается
несостоявшимся и поднимается исключение — иначе модель в приложении могла бы
тихо вести себя иначе, чем на тренировке.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

# Поддержка запуска `python experiments/export_onnx.py` без -m.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.config import ExportConfig, ModelConfig  # noqa: E402
from experiments.models import build_model  # noqa: E402
from experiments.utils import get_logger  # noqa: E402

log = get_logger(__name__)


def export_to_onnx(
    model: torch.nn.Module,
    onnx_path: Path,
    image_size: int = 224,
    opset_version: int = 17,
    dynamic_batch: bool = True,
    sanity_check_atol: float = 1e-4,
) -> None:
    """Экспортирует модель в ONNX (на CPU) и проверяет совпадение логитов."""
    onnx_path.parent.mkdir(parents=True, exist_ok=True)

    model = model.eval().to("cpu")
    dummy = torch.randn(1, 3, image_size, image_size)

    dynamic_axes = (
        {"input": {0: "batch"}, "logits": {0: "batch"}} if dynamic_batch else None
    )

    # dynamo=False — стабильный TorchScript-экспортёр; новый dynamo-путь в torch 2.11
    # ломается из-за рассинхрона onnxscript/onnx_ir, а нам нужна предсказуемость.
    torch.onnx.export(
        model,
        dummy,
        str(onnx_path),
        input_names=["input"],
        output_names=["logits"],
        opset_version=opset_version,
        dynamic_axes=dynamic_axes,
        dynamo=False,
    )
    log.info("Сохранил ONNX в %s", onnx_path)

    with torch.no_grad():
        torch_logits = model(dummy).numpy()
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    onnx_logits = session.run(None, {"input": dummy.numpy()})[0]

    max_abs_diff = float(np.max(np.abs(torch_logits - onnx_logits)))
    if max_abs_diff > sanity_check_atol:
        raise RuntimeError(
            "ONNX логиты расходятся с PyTorch: "
            f"max|diff|={max_abs_diff:.6f} > atol={sanity_check_atol}"
        )
    log.info("ONNX sanity-check пройден: max|diff|=%.2e", max_abs_diff)


def _cli() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, required=True,
                   help="Путь к .pt чекпоинту, который надо экспортировать.")
    p.add_argument("--model", type=str, default="convnext_tiny")
    p.add_argument("--num-classes", type=int, default=3)
    p.add_argument("--onnx-path", type=Path, default=None,
                   help="По умолчанию — app/model.onnx (см. ExportConfig.onnx_path).")
    p.add_argument("--image-size", type=int, default=224)
    args = p.parse_args()

    export_cfg = ExportConfig()
    onnx_path = args.onnx_path or export_cfg.onnx_path

    model_cfg = ModelConfig(
        name=args.model,
        num_classes=args.num_classes,
        freeze_strategy="none",  # для инференса freeze не имеет значения
    )
    model = build_model(model_cfg)

    state = torch.load(args.checkpoint, map_location="cpu")
    if isinstance(state, dict) and "model" in state:
        state = state["model"]
    model.load_state_dict(state)

    export_to_onnx(
        model,
        onnx_path=onnx_path,
        image_size=args.image_size,
        opset_version=export_cfg.opset_version,
        dynamic_batch=export_cfg.onnx_dynamic_batch,
        sanity_check_atol=export_cfg.sanity_check_atol,
    )


if __name__ == "__main__":
    _cli()
