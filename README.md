# Fine-Tuning — отчёт по проекту ML_Lab-3

Учебный проект по transfer learning'у предобученных моделей классификации изображений
из библиотеки [`timm`](https://github.com/huggingface/pytorch-image-models). Курс ММДМР,
3 курс веб-технологий.

## Задача

Бинарно-кратная классификация изображений на **3 класса**:

| папка   | подпись | примеры                                |
|---------|---------|----------------------------------------|
| `books` | книги   | книги (обложка, стопка, корешок)       |
| `shoes` | обувь   | обувь любого типа                      |
| `cups`  | чашки   | чашки/кружки                           |

Собственный датасет, **30 изображений на класс** (90 всего), собранный вручную.

## Что было сделано

### 1. Структура проекта и окружение

- Python **3.11** + [`uv`](https://docs.astral.sh/uv/) для управления зависимостями
  (закреплено в `.python-version` и `pyproject.toml`).
- Обучение — на GPU (CUDA 12.8, NVIDIA RTX 4070 SUPER), `torch 2.11.0+cu128`.
- Конечный инференс через ONNX — на CPU, никакого PyTorch в рантайме приложения.
- Все гиперпараметры — в `@dataclass(frozen=True)` (`DataConfig`, `ModelConfig`,
  `TrainConfig`, `ExportConfig`) в [experiments/config.py](experiments/config.py).
  Магических чисел в функциях нет.

### 2. Воспроизводимость

В [experiments/utils.py](experiments/utils.py) функция `set_seed(seed)` фиксирует
`random`, `numpy`, `torch` (CPU и CUDA), `cudnn.deterministic=True`. `DataLoader`
получает `worker_init_fn` и `generator=torch.Generator().manual_seed(seed)`.
При одинаковом `seed=42` все 6 запусков делят один и тот же сплит и одинаковый
порядок батчей.

### 3. Препроцессинг

`experiments/data.py::build_eval_transform` — единственный источник правды для
val/test/инференса. Импортируется как есть в [app/preprocess.py](app/preprocess.py) —
никакой копипасты, расхождения между train и инференсом исключены.

### 4. Эксперименты

Две модели из **разных семейств** timm:

- `convnext_tiny` — современная CNN (~28M параметров).
- `vit_small_patch16_224` — Vision Transformer (~22M параметров).

На каждой — три стратегии freeze/unfreeze (обоснование — в docstring
[experiments/models.py](experiments/models.py)):

- **linear_probe** — заморожено всё, кроме головы. Бейзлайн.
- **last_block** — голова + последний этап backbone.
- **discriminative** — учим всё, но backbone с LR в 10 раз ниже головы.

Итого 6 запусков. Оркестратор — [experiments/compare_runs.py](experiments/compare_runs.py),
все артефакты в [experiments/artifacts/full_compare/](experiments/artifacts/full_compare/).

Гиперпараметры всех запусков (фиксированы): 5 эпох, batch=32, lr=1e-3,
optimizer=AdamW, weight_decay=1e-4.

### 5. Результаты

| модель              | freeze         | trainable    | val acc | **test acc** | test loss | время |
|---------------------|----------------|--------------|---------|--------------|-----------|-------|
| convnext_tiny       | linear_probe   | 2 307 (0.01%) | 1.000   | **1.000**   | 0.0992    | 17.0с |
| convnext_tiny       | last_block     | 15.5M (55.6%) | 1.000   | **1.000**   | **0.0002** | 13.8с |
| convnext_tiny       | discriminative | 27.8M (100%)  | 1.000   | **1.000**   | 0.0159    | 15.8с |
| vit_small_patch16_224 | linear_probe   | 1 155 (0.01%) | 1.000   | **0.833** ⚠ | 0.3332    | 13.0с |
| vit_small_patch16_224 | last_block     | 1.78M (8.2%)  | 1.000   | **1.000**   | 0.0018    | 13.5с |
| vit_small_patch16_224 | discriminative | 21.7M (100%)  | 1.000   | **1.000**   | 0.0627    | 13.3с |

Тестовая выборка — 12 изображений (стратифицированный сплит 70/15/15).

**Графики:**

- [experiments/artifacts/full_compare/learning_curves.png](experiments/artifacts/full_compare/learning_curves.png) — кривые loss и accuracy для всех 6 запусков.
- [experiments/artifacts/full_compare/confusion_matrices.png](experiments/artifacts/full_compare/confusion_matrices.png) — confusion matrix лучших ConvNeXt и ViT.
- [experiments/artifacts/full_compare/classification_reports.txt](experiments/artifacts/full_compare/classification_reports.txt) — precision/recall/F1 по классам для всех 6 запусков.
- [experiments/artifacts/full_compare/summary.csv](experiments/artifacts/full_compare/summary.csv) — таблица выше как CSV.

### 6. Выводы

1. **5 из 6 конфигураций дают 100% test accuracy.** Это объясняется не качеством
   архитектуры, а лёгкостью задачи: книги/обувь/чашки — визуально хорошо разделимые
   классы, и фичи ImageNet-1k уже их «видели». На 12 тестовых изображениях все
   разумные подходы дают идеальный результат.
2. **Единственный «провал» — ViT с linear_probe (83.3%).** У трансформера
   замороженные фичи без адаптации хуже подходят для linear-probing, чем у CNN —
   это известное свойство ViT, которое красиво воспроизвелось.
3. **Самая «уверенная» модель — `convnext_tiny / last_block`** с test loss
   `0.0002`, что на два порядка ниже остальных. Хотя accuracy одинаковая,
   эта конфигурация даёт самые острые softmax-распределения.
4. **Время обучения ~13–17 сек на эпоху × 5 эпох** — почти не зависит от числа
   обучаемых параметров. На таком маленьком датасете bottleneck — загрузка
   данных, а не GPU compute.

### 7. Победитель и ONNX

По тай-брейку (минимальное время обучения среди моделей с test acc=1.0)
победил **`vit_small_patch16_224 / discriminative`** (13.3с, test acc=1.0,
val acc=1.0). Метаданные — в [experiments/artifacts/full_compare/winner.json](experiments/artifacts/full_compare/winner.json).

**ONNX-экспорт:**

- `opset_version=17`, `dynamic_axes={'input': {0: 'batch'}, 'logits': {0: 'batch'}}`,
  `dynamo=False` (стабильный TorchScript-экспортёр).
- Sanity-check: PyTorch и `onnxruntime` (CPU) на одном dummy-входе дают логиты,
  совпадающие до `max|diff|=7.45e-7` — **на 2 порядка ниже** требуемого
  `atol=1e-4`. Расхождения нет.
- Финальная модель: `app/model.onnx`.

### 8. Приложение

[app/app.py](app/app.py) — Gradio-демо на CPU через `onnxruntime`. В рантайме
никакого PyTorch и timm: только onnxruntime + numpy + PIL + gradio.
Препроцессинг импортируется из `experiments.data` — он гарантированно идентичен
тренировочному.

```powershell
uv run python app/app.py
# → http://127.0.0.1:7860
```

## Воспроизведение

### Установка окружения

```powershell
uv sync
```

Если стандартный `uv sync` поставил CPU-сборку torch, а нужна GPU — она тянется
через индекс из `pyproject.toml`:

```toml
[[tool.uv.index]]
name = "pytorch-cu128"
url = "https://download.pytorch.org/whl/cu128"
explicit = true

[tool.uv.sources]
torch = { index = "pytorch-cu128" }
torchvision = { index = "pytorch-cu128" }
```

Под другую CUDA — поменять `cu128` (`cu121`, `cu124`, `cu126`) и сделать
`uv sync --reinstall-package torch --reinstall-package torchvision`.

### Подготовка датасета

```
data/raw/
├── books/   ← ≥30 изображений книг
├── shoes/   ← ≥30 изображений обуви
└── cups/    ← ≥30 изображений чашек
```

Подробнее — [data/README.md](data/README.md). Папка `data/raw/` в `.gitignore` —
датасет в репозиторий не коммитится.

### Запуск

```powershell
# полный прогон сравнения 2×3 + ONNX-экспорт победителя
uv run python experiments/compare_runs.py

# одиночный запуск (для отладки или фиксации победителя)
uv run python experiments/train.py --model convnext_tiny --freeze last_block --export-onnx

# Gradio-приложение поверх app/model.onnx
uv run python app/app.py
```

## Структура

```
.
├── README.md                              ← этот файл
├── pyproject.toml                         ← uv-конфиг
├── .python-version                        ← закреплён Python 3.11
├── .gitignore
├── data/
│   ├── README.md                          ← описание датасета
│   ├── raw/{books,shoes,cups}/            ← сырые изображения (под .gitignore)
│   └── processed/                         ← резерв для производных артефактов
├── experiments/
│   ├── config.py                          ← TrainConfig, ModelConfig, DataConfig, ExportConfig
│   ├── data.py                            ← Dataset, DataLoader, единый препроцессинг
│   ├── models.py                          ← timm-фабрика, замена головы, freeze-стратегии
│   ├── engine.py                          ← train/val/predict циклы
│   ├── utils.py                           ← set_seed, логирование, resolve_device
│   ├── export_onnx.py                     ← ONNX-экспорт + sanity-check логитов
│   ├── train.py                           ← параметризованный CLI-скрипт обучения
│   ├── compare_runs.py                    ← оркестратор полного сравнения 2×3
│   ├── notebooks/experiments.ipynb        ← интерактивный ноутбук со всеми разделами
│   └── artifacts/
│       └── full_compare/                  ← summary.csv, графики, ONNX победителя
└── app/
    ├── app.py                             ← Gradio + onnxruntime (CPU)
    ├── preprocess.py                      ← обёртка над experiments.data
    └── model.onnx                         ← финальная модель для инференса
```

## Стек

`Python 3.11` · `PyTorch 2.11.0+cu128` · `timm 1.0.27` · `onnx 1.19.0` ·
`onnxruntime 1.26.0` (CPU) · `gradio 6.14.0` · `scikit-learn` · `matplotlib` ·
`seaborn` · `jupyterlab` · `uv`
