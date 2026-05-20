"""Параметризованный скрипт обучения + экспорт лучшей модели в ONNX.

Запуск (с CWD = Fine-Tuning/):

    uv run python experiments/train.py                              # дефолты из dataclass
    uv run python experiments/train.py --model vit_small_patch16_224 \\
        --freeze last_block --epochs 10 --lr 5e-4 --export-onnx
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

import torch
from torch import nn

# Поддержка запуска `python experiments/train.py` без -m.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.config import DataConfig, ExportConfig, ModelConfig, TrainConfig  # noqa: E402
from experiments.data import make_dataloaders  # noqa: E402
from experiments.engine import evaluate, train_one_epoch  # noqa: E402
from experiments.export_onnx import export_to_onnx  # noqa: E402
from experiments.models import build_model, build_optimizer, count_trainable  # noqa: E402
from experiments.utils import get_logger, resolve_device, set_seed  # noqa: E402

log = get_logger("train")


def parse_args() -> argparse.Namespace:
    train_def = TrainConfig()
    model_def = ModelConfig()
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=model_def.name,
                   help="Имя timm-модели. Пример: convnext_tiny, vit_small_patch16_224.")
    p.add_argument("--freeze", default=model_def.freeze_strategy,
                   choices=["none", "linear_probe", "last_block", "discriminative"])
    p.add_argument("--epochs", type=int, default=train_def.epochs)
    p.add_argument("--batch-size", type=int, default=train_def.batch_size)
    p.add_argument("--lr", type=float, default=train_def.lr)
    p.add_argument("--weight-decay", type=float, default=train_def.weight_decay)
    p.add_argument("--optimizer", default=train_def.optimizer, choices=["adamw", "sgd"])
    p.add_argument("--num-workers", type=int, default=train_def.num_workers)
    p.add_argument("--seed", type=int, default=train_def.seed)
    p.add_argument("--device", default=train_def.device,
                   help="cuda | cpu. cuda автоматически откатывается на cpu, если недоступна.")
    p.add_argument("--run-id", default=None,
                   help="Имя запуска для папки артефактов. По умолчанию {model}_{freeze}_{timestamp}.")
    p.add_argument("--export-onnx", action="store_true",
                   help="После обучения экспортировать best checkpoint в ONNX (app/model.onnx).")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    train_cfg = TrainConfig(
        seed=args.seed,
        epochs=args.epochs,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        lr=args.lr,
        weight_decay=args.weight_decay,
        optimizer=args.optimizer,
        device=args.device,
    )
    model_cfg = ModelConfig(name=args.model, freeze_strategy=args.freeze)
    data_cfg = DataConfig()
    export_cfg = ExportConfig()

    run_id = args.run_id or f"{model_cfg.name}_{model_cfg.freeze_strategy}_{int(time.time())}"
    artifacts = train_cfg.artifacts_dir / run_id
    artifacts.mkdir(parents=True, exist_ok=True)
    log.info("Run id: %s", run_id)
    log.info("Артефакты: %s", artifacts)

    # Полный snapshot конфига рядом с артефактами — для воспроизводимости.
    def _serialise(cfg) -> dict:
        return {k: str(v) if isinstance(v, Path) else v for k, v in asdict(cfg).items()}

    with (artifacts / "config.json").open("w", encoding="utf-8") as f:
        json.dump({
            "data": _serialise(data_cfg),
            "model": _serialise(model_cfg),
            "train": _serialise(train_cfg),
            "export": _serialise(export_cfg),
        }, f, indent=2, ensure_ascii=False)

    generator = set_seed(train_cfg.seed)
    device = resolve_device(train_cfg.device)
    log.info("Device: %s", device)

    train_loader, val_loader, test_loader = make_dataloaders(data_cfg, train_cfg, generator)
    log.info(
        "Размеры: train=%d, val=%d, test=%d",
        len(train_loader.dataset), len(val_loader.dataset), len(test_loader.dataset),
    )

    model = build_model(model_cfg).to(device)
    trainable, total = count_trainable(model)
    log.info(
        "Параметры: trainable=%s / total=%s (%.2f%%)",
        f"{trainable:,}", f"{total:,}", 100 * trainable / total,
    )

    optimizer = build_optimizer(
        model,
        lr=train_cfg.lr,
        weight_decay=train_cfg.weight_decay,
        optimizer_name=train_cfg.optimizer,
        freeze_strategy=model_cfg.freeze_strategy,
        backbone_lr_ratio=train_cfg.backbone_lr_ratio,
    )
    criterion = nn.CrossEntropyLoss()

    history: list[dict] = []
    best_val_acc = -1.0
    best_ckpt = artifacts / "best.pt"

    for epoch in range(1, train_cfg.epochs + 1):
        t0 = time.time()
        tr = train_one_epoch(model, train_loader, criterion, optimizer, device)
        va = evaluate(model, val_loader, criterion, device)
        dt = time.time() - t0
        log.info(
            "Epoch %02d/%d | train loss=%.4f acc=%.4f | val loss=%.4f acc=%.4f | %.1fs",
            epoch, train_cfg.epochs, tr.loss, tr.accuracy, va.loss, va.accuracy, dt,
        )
        history.append({
            "epoch": epoch,
            "train_loss": tr.loss, "train_acc": tr.accuracy,
            "val_loss": va.loss, "val_acc": va.accuracy,
            "epoch_time_sec": dt,
        })
        if va.accuracy > best_val_acc:
            best_val_acc = va.accuracy
            torch.save(
                {"model": model.state_dict(), "epoch": epoch, "val_acc": va.accuracy},
                best_ckpt,
            )
            log.info("Сохранил лучший чекпоинт (val_acc=%.4f)", va.accuracy)

    with (artifacts / "history.json").open("w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    te = evaluate(model, test_loader, criterion, device)
    log.info("Test: loss=%.4f acc=%.4f", te.loss, te.accuracy)
    with (artifacts / "test_metrics.json").open("w", encoding="utf-8") as f:
        json.dump({
            "test_loss": te.loss,
            "test_acc": te.accuracy,
            "best_val_acc": best_val_acc,
        }, f, indent=2)

    if args.export_onnx:
        log.info("Загружаю best checkpoint и экспортирую в ONNX")
        state = torch.load(best_ckpt, map_location="cpu")
        model.load_state_dict(state["model"])
        # Копия рядом с артефактами запуска…
        export_to_onnx(
            model,
            onnx_path=artifacts / "model.onnx",
            image_size=data_cfg.image_size,
            opset_version=export_cfg.opset_version,
            dynamic_batch=export_cfg.onnx_dynamic_batch,
            sanity_check_atol=export_cfg.sanity_check_atol,
        )
        # …и финальный — туда, откуда его читает приложение.
        export_to_onnx(
            model,
            onnx_path=export_cfg.onnx_path,
            image_size=data_cfg.image_size,
            opset_version=export_cfg.opset_version,
            dynamic_batch=export_cfg.onnx_dynamic_batch,
            sanity_check_atol=export_cfg.sanity_check_atol,
        )


if __name__ == "__main__":
    main()
