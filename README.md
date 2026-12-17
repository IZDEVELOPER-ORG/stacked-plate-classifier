# Stacked License Plate Classifier

Бинарный классификатор вырезок номерных знаков: **stacked** (двухстрочный номер, в разметке есть `/`) и **not_stacked** (однострочный).

Архитектура задаётся `MODEL_TYPE`. Доступны `mobilenet_v2`, `mobilenet_v3_large`, `efficientnet_b0`, `efficientnet_b2`, `efficientnet_v2_s`, `resnet18`, `resnet34`, `resnet50`, `convnext_tiny`, `swin_t`. Голова всегда на один логит, обучение с нуля через `models/architectures.py`.

```text
stacked-plate-classifier/
├── configs/
│   ├── config.yaml            # подготовка данных, обучение, тест по test.csv
│   ├── config_lpr_data.yaml   # тест по проекту LPR (extracted.csv + csv проекта)
│   └── ensemble.yaml          # ансамбль по уже посчитанным predictions.csv
├── models/
│   └── architectures.py
├── src/
│   ├── prepare_data.py
│   ├── train.py               # обучение выбранной архитектуры с нуля
│   ├── train_pretrain.py      # старый fine-tune MobileNetV2 с ImageNet-весами
│   ├── test.py                # held-out test.csv
│   ├── test_lpr_data.py       # кадры одного проекта LPR
│   └── ensemble.py
├── prepare_data.sh
├── train.sh
├── test.sh
├── test_lpr_data.sh
├── ensemble.sh
└── requirements.txt
```

Датасет, чекпоинты и отчёты в git не входят: `prepared_dataset/`, `checkpoints/`, `results/`.

```bash
git clone https://github.com/IZDEVELOPER-ORG/stacked-plate-classifier.git
cd stacked-plate-classifier
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Команды ниже запускаются из корня репозитория. Имя конфига передаётся без каталога: скрипты сами читают его из `configs/`.

## 1. Подготовка данных

CSV проектов берутся из ReviewTool. `src/prepare_data.py` оставляет кадры `PLATE`, `REAR_PLATE`, `FRONT_PLATE` со статусами qualified и reviewed, класс ставит по `/` в `LP Number` и раскладывает файлы в `OUTPUT_DIR` (`train.csv`, `val.csv`, `test.csv` и папки с картинками). Список проектов и доли сплита — в `configs/config.yaml`.

```bash
bash prepare_data.sh
python src/prepare_data.py --cfg_name=config.yaml
```

## 2. Обучение

`bash train.sh` вызывает `src/train.py`. Модель создаётся без предобученных весов. Вырезка дополняется до соотношения `IMAGE_WIDTH` × `IMAGE_HEIGHT` (в конфиге 256×128) и кэшируется в RAM. Лосс — `BCEWithLogitsLoss` с `pos_weight` по дисбалансу классов, оптимизатор — AdamW, learning rate с коротким warmup и cosine decay. Лучший чекпоинт по accuracy на валидации пишется в `checkpoints/<timestamp>/<MODEL_TYPE>_<time>_acc_<acc>.pth`.

```bash
bash train.sh
python src/train.py --cfg_name=config.yaml
```

`src/train_pretrain.py` — отдельный старый сценарий: ImageNet MobileNetV2, замороженный экстрактор и квадратный паддинг до 224×224. Своего shell-скрипта у него нет.

```bash
python src/train_pretrain.py --cfg_name=config.yaml
```

## 3. Тест по held-out CSV

`src/test.py` читает `TEST_CSV_PATH`, `MODEL_PATH` и `MODEL_TYPE` из `configs/config.yaml`. Картинки идут батчами размера `BATCH_SIZE`. В `EVAL_OUTPUT_DIR` появляются `predictions.csv`, `evaluation.csv` и папки `correct/` и `incorrect/` с баннером на кадре.

```bash
bash test.sh
python src/test.py --cfg_name=config.yaml
```

## 4. Тест проекта LPR

`src/test_lpr_data.py` соединяет `EXTRACTED_CSV_PATH` и `PROJECT_CSV_PATH`. Класс берётся из символа `STACKED_SYMBOL` в номере (по умолчанию `/`). Активная пара `MODEL_TYPE` / `MODEL_PATH` — единственная раскомментированная в `configs/config_lpr_data.yaml`.

В `EVAL_OUTPUT_DIR` пишутся `predictions.csv`, `errors.csv`, `evaluation.csv` и `rt_<project_id>.txt` для ReviewTool. Картинки `correct/` и `incorrect/` сохраняются только при `SAVE_IMAGES: true`.

```bash
bash test_lpr_data.sh
python src/test_lpr_data.py --cfg_name=config_lpr_data.yaml
```

## 5. Ensemble

`src/ensemble.py` не гоняет сеть. Он читает уже посчитанные `results/<model>/<project_id>/predictions.csv` и считает три решения: `soft_voting`, `majority_voting`, `or_voting`. Веса soft voting задаются в `WEIGHTS`; `null` значит равные веса.

Общая таблица моделей и методов — `EVAL_OUTPUT_DIR/evaluation.csv`. Для каждого метода отдельно лежат `predictions.csv`, `errors.csv` и `rt_<project_id>.txt`.

```bash
bash ensemble.sh
python src/ensemble.py --cfg_name=ensemble.yaml
```

## Предобработка

В `src/train.py`, `src/test.py` и `src/test_lpr_data.py` прямоугольная вырезка дополняется серыми полями до соотношения `IMAGE_WIDTH` / `IMAGE_HEIGHT`, затем ресайзится до этого размера. Так пропорции символов не сжимаются в квадрат. На обучении добавляются поворот до 5° и ColorJitter по яркости и контрасту. Нормализация везде ImageNet: mean `[0.485, 0.456, 0.406]`, std `[0.229, 0.224, 0.225]`.
