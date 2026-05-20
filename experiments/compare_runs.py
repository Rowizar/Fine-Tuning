"""Полное сравнение: 2 модели из разных семейств × 3 freeze-стратегии.

Запускается ОДИН РАЗ:

    uv run python experiments/compare_runs.py

Собирает все артефакты в `experiments/artifacts/full_compare/`:
- `summary.csv` — таблица: model, freeze, trainable_params, best_val_acc, test_acc, train_time_sec
- `learning_curves.png` — val loss/acc по эпохам для всех 6 запусков
- `confusion_matrices.png` — confusion matrix лучшего сетапа каждой модели
- `classification_reports.txt` — precision/recall/F1 по классам для всех 6 запусков
- `winner.json` — кто победил
- `winner_model.onnx` — экспорт победителя рядом с артефактами
- `<model>_<freeze>/` — папка на каждый запуск: `best.pt`, `history.json`, `test_predictions.npz`

После завершения переэкспортит победителя в `app/model.onnx`,
чтобы Gradio-приложение сразу использовало лучшую модель.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from sklearn.metrics import classification_report, confusion_matrix
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.config import (  # noqa: E402
    CLASS_LABELS_RU,
    CLASS_NAMES,
    DataConfig,
    ExportConfig,
    ModelConfig,
    TrainConfig,
)
from experiments.data import make_dataloaders  # noqa: E402
from experiments.engine import evaluate, predict, train_one_epoch  # noqa: E402
from experiments.export_onnx import export_to_onnx  # noqa: E402
from experiments.models import build_model, build_optimizer, count_trainable  # noqa: E402
from experiments.utils import get_logger, resolve_device, set_seed  # noqa: E402

log = get_logger("compare")

OUT = Path(__file__).resolve().parents[1] / "experiments" / "artifacts" / "full_compare"

EPOCHS = 5
SEED = 42
LR = 1e-3
BATCH = 32
WEIGHT_DECAY = 1e-4

COMBINATIONS: list[tuple[str, str]] = [
    ("convnext_tiny", "linear_probe"),
    ("convnext_tiny", "last_block"),
    ("convnext_tiny", "discriminative"),
    ("vit_small_patch16_224", "linear_probe"),
    ("vit_small_patch16_224", "last_block"),
    ("vit_small_patch16_224", "discriminative"),
]


def run_one(model_name: str, freeze: str, device: torch.device, data_cfg: DataConfig) -> dict:
    # Один seed для всех запусков → одинаковый сплит и одинаковый порядок батчей.
    gen = set_seed(SEED)

    train_cfg = TrainConfig(epochs=EPOCHS, batch_size=BATCH, num_workers=0, lr=LR,
                            weight_decay=WEIGHT_DECAY)
    model_cfg = ModelConfig(name=model_name, freeze_strategy=freeze)

    train_loader, val_loader, test_loader = make_dataloaders(data_cfg, train_cfg, gen)
    model = build_model(model_cfg).to(device)
    trainable, total = count_trainable(model)
    log.info("  params: trainable=%s / total=%s (%.2f%%)",
             f"{trainable:,}", f"{total:,}", 100 * trainable / total)

    optimizer = build_optimizer(model, lr=LR, weight_decay=WEIGHT_DECAY,
                                optimizer_name="adamw", freeze_strategy=freeze)
    criterion = nn.CrossEntropyLoss()

    history: list[dict] = []
    best_val_acc = -1.0
    best_state: dict[str, torch.Tensor] | None = None
    t_start = time.time()
    for epoch in range(1, EPOCHS + 1):
        tr = train_one_epoch(model, train_loader, criterion, optimizer, device)
        va = evaluate(model, val_loader, criterion, device)
        history.append({"epoch": epoch,
                        "train_loss": tr.loss, "train_acc": tr.accuracy,
                        "val_loss": va.loss, "val_acc": va.accuracy})
        log.info("  epoch %02d/%d | train acc=%.3f | val acc=%.3f",
                 epoch, EPOCHS, tr.accuracy, va.accuracy)
        if va.accuracy > best_val_acc:
            best_val_acc = va.accuracy
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    train_time = time.time() - t_start

    assert best_state is not None
    model.load_state_dict(best_state)
    te = evaluate(model, test_loader, criterion, device)
    y_true, y_pred = predict(model, test_loader, device)

    run_dir = OUT / f"{model_name}_{freeze}"
    run_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"model": best_state, "model_name": model_name, "freeze": freeze},
               run_dir / "best.pt")
    (run_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    np.savez(run_dir / "test_predictions.npz",
             y_true=y_true.numpy(), y_pred=y_pred.numpy())

    return {
        "model": model_name, "freeze": freeze,
        "trainable_params": trainable, "total_params": total,
        "best_val_acc": best_val_acc,
        "test_acc": te.accuracy, "test_loss": te.loss,
        "train_time_sec": train_time,
        "history": history,
        "y_true": y_true.numpy(), "y_pred": y_pred.numpy(),
        "best_state": best_state,
    }


def plot_learning_curves(results: list[dict], path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
    for r in results:
        hist = pd.DataFrame(r["history"])
        label = f"{r['model'].replace('vit_small_patch16_224','vit_small')}/{r['freeze']}"
        axes[0].plot(hist["epoch"], hist["train_loss"], "--", alpha=0.4)
        axes[0].plot(hist["epoch"], hist["val_loss"], label=label, linewidth=1.8)
        axes[1].plot(hist["epoch"], hist["train_acc"], "--", alpha=0.4)
        axes[1].plot(hist["epoch"], hist["val_acc"], label=label, linewidth=1.8)
    axes[0].set_title("Loss (val сплошной, train пунктир)")
    axes[0].set_xlabel("epoch"); axes[0].set_ylabel("loss"); axes[0].grid(True, alpha=0.3)
    axes[1].set_title("Accuracy (val сплошной, train пунктир)")
    axes[1].set_xlabel("epoch"); axes[1].set_ylabel("accuracy"); axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc="lower right", fontsize=8)
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()


def plot_confusion_matrices(results: list[dict], path: Path) -> None:
    by_model: dict[str, dict] = {}
    for r in results:
        cur = by_model.get(r["model"])
        if cur is None or r["test_acc"] > cur["test_acc"]:
            by_model[r["model"]] = r

    display_names = [CLASS_LABELS_RU[c] for c in CLASS_NAMES]
    fig, axes = plt.subplots(1, len(by_model), figsize=(5 * len(by_model), 4))
    if len(by_model) == 1:
        axes = [axes]
    for ax, (model_name, r) in zip(axes, by_model.items()):
        cm = confusion_matrix(r["y_true"], r["y_pred"],
                              labels=list(range(len(CLASS_NAMES))))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                    xticklabels=display_names, yticklabels=display_names,
                    ax=ax, cbar=False)
        ax.set_title(f"{model_name}\n{r['freeze']} | test acc={r['test_acc']:.3f}")
        ax.set_xlabel("predicted"); ax.set_ylabel("true")
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()


def write_classification_reports(results: list[dict], path: Path) -> None:
    display_names = [CLASS_LABELS_RU[c] for c in CLASS_NAMES]
    with path.open("w", encoding="utf-8") as f:
        for r in results:
            f.write(f"=== {r['model']} / {r['freeze']} | test acc={r['test_acc']:.3f} ===\n")
            f.write(classification_report(r["y_true"], r["y_pred"],
                                          target_names=display_names,
                                          digits=3, zero_division=0))
            f.write("\n")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    device = resolve_device("cuda")
    log.info("Device: %s | Output dir: %s", device, OUT)
    data_cfg = DataConfig()

    results: list[dict] = []
    for model_name, freeze in COMBINATIONS:
        log.info("=== %s / %s ===", model_name, freeze)
        results.append(run_one(model_name, freeze, device, data_cfg))

    summary = pd.DataFrame([{
        "model": r["model"],
        "freeze": r["freeze"],
        "trainable_params": r["trainable_params"],
        "total_params": r["total_params"],
        "best_val_acc": round(r["best_val_acc"], 4),
        "test_acc": round(r["test_acc"], 4),
        "test_loss": round(r["test_loss"], 4),
        "train_time_sec": round(r["train_time_sec"], 1),
    } for r in results])
    summary.to_csv(OUT / "summary.csv", index=False)
    log.info("Summary:\n%s", summary.to_string(index=False))

    plot_learning_curves(results, OUT / "learning_curves.png")
    plot_confusion_matrices(results, OUT / "confusion_matrices.png")
    write_classification_reports(results, OUT / "classification_reports.txt")

    # Победитель: тай-брейк по train_time_sec (быстрее — лучше при равной точности).
    winner = max(results, key=lambda r: (r["test_acc"], -r["train_time_sec"]))
    log.info("Winner: %s / %s | test acc=%.4f | train %.1fs",
             winner["model"], winner["freeze"],
             winner["test_acc"], winner["train_time_sec"])

    (OUT / "winner.json").write_text(json.dumps({
        "model": winner["model"], "freeze": winner["freeze"],
        "test_acc": winner["test_acc"],
        "best_val_acc": winner["best_val_acc"],
        "train_time_sec": winner["train_time_sec"],
        "trainable_params": winner["trainable_params"],
        "total_params": winner["total_params"],
    }, indent=2, ensure_ascii=False), encoding="utf-8")

    # Восстановим веса в чистой модели и экспортируем ONNX.
    winner_cfg = ModelConfig(name=winner["model"], freeze_strategy="none")
    winner_model = build_model(winner_cfg)
    winner_model.load_state_dict(winner["best_state"])

    export_cfg = ExportConfig()
    export_to_onnx(winner_model, onnx_path=OUT / "winner_model.onnx",
                   image_size=data_cfg.image_size,
                   opset_version=export_cfg.opset_version,
                   dynamic_batch=export_cfg.onnx_dynamic_batch,
                   sanity_check_atol=export_cfg.sanity_check_atol)
    export_to_onnx(winner_model, onnx_path=export_cfg.onnx_path,
                   image_size=data_cfg.image_size,
                   opset_version=export_cfg.opset_version,
                   dynamic_batch=export_cfg.onnx_dynamic_batch,
                   sanity_check_atol=export_cfg.sanity_check_atol)
    log.info("ONNX победителя сохранён в %s и %s",
             OUT / "winner_model.onnx", export_cfg.onnx_path)
    log.info("Готово.")


if __name__ == "__main__":
    main()
