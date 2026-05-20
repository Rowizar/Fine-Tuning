"""Gradio-приложение: классификация изображения через ONNX-модель на CPU.

В рантайме приложение использует ТОЛЬКО onnxruntime — никакого torch/timm.
Это намеренно: финальная цель — инференс на любой машине без CUDA и PyTorch.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import gradio as gr  # noqa: E402
import numpy as np  # noqa: E402
import onnxruntime as ort  # noqa: E402

from app.preprocess import CLASSES, CLASSES_DISPLAY, preprocess_image  # noqa: E402

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "model.onnx"


def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


_session: ort.InferenceSession | None = None


def get_session() -> ort.InferenceSession:
    global _session
    if _session is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Не нашёл {MODEL_PATH}. Сначала обучи модель: "
                "`uv run python experiments/train.py --export-onnx`."
            )
        _session = ort.InferenceSession(
            str(MODEL_PATH), providers=["CPUExecutionProvider"]
        )
    return _session


def classify(image) -> dict[str, float]:
    if image is None:
        return {}
    arr = preprocess_image(image)
    session = get_session()
    logits = session.run(None, {"input": arr})[0]
    probs = _softmax(logits)[0]
    # В UI показываем русские подписи, но порядок индексов остаётся как у модели.
    return {CLASSES_DISPLAY[i]: float(probs[i]) for i in range(len(CLASSES))}


def build_demo() -> gr.Blocks:
    with gr.Blocks(title="ML_Lab-3 — классификация изображений") as demo:
        gr.Markdown(
            "# Классификация изображений\n"
            f"Классы: **{', '.join(CLASSES_DISPLAY)}**.\n\n"
            "Загрузи фото — модель (ONNX, CPU) вернёт вероятности по каждому классу."
        )
        with gr.Row():
            inp = gr.Image(type="pil", label="Изображение")
            out = gr.Label(num_top_classes=len(CLASSES), label="Предсказание")
        inp.change(classify, inputs=inp, outputs=out)
    return demo


if __name__ == "__main__":
    build_demo().launch(server_name="127.0.0.1", server_port=7860)
