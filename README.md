# BirdCLEF+ 2026

Розпізнавання 234 видів (птахи, амфібії, комахи, ссавці, рептилії) у 5-с вікнах хвилинних саундскейпів з Пантаналу. Модель - EfficientNet-B0 на лог-мел-спектрограмі, з GRU по часу всередині вікна і дистиляцією ембедінгів Perch v2. Фінальний сабміт - ранговий ансамбль кількох таких моделей.

## Структура

```
src/
  audio.py       читання 5-с вікон з .ogg
  features.py    лог-мел-спектрограма (рахується всередині моделі)
  folds.py       5 фолдів за групами «сайт + доба»
  dataset.py     датасети для тренування і валідації
  model.py       AudioClassifier: CNN, часовий блок, голова
  train.py       тренування одного фолду або моделі на всіх даних
  inference.py   передбачення, ансамбль, сабміт
  metrics.py     метрика змагання і її варіанти для локальної валідації
  submission.py  row_id тесту, згладжування, ранговий ансамбль, запис CSV
  perch.py       ембедінги і бали Perch v2 (вчитель)
  teacher.py     читання готових ембедінгів вчителя під час тренування
  probe.py       перевірка Perch як вчителя на збережених ембедінгах
eda_v2.ipynb                      розвідувальний аналіз даних
notebooks/01_data_checks.ipynb    перевірки даних, на яких тримаються рішення пайплайну
notebooks/03_experiments.ipynb    журнал локальної валідації
notebooks/train_kaggle.ipynb      приклад тренування на Kaggle
notebooks/inference_kaggle.ipynb  приклад сабміту на Kaggle
folds.csv, train_audio_lengths.csv
```

## Середовище

Python 3.13, torch 2.9.1, torchaudio 2.9.1, timm 1.0.31, soundfile, numpy, pandas, scikit-learn. TensorFlow потрібен лише для розрахунку ембедінгів Perch.

## Запуск

Команди запускаються з кореня проєкту. `<data>` - папка з даними змагання.

Підготовчі файли вже є в проєкті. Щоб створити їх заново:
```
python src/folds.py   --root <data> --out folds.csv
python src/dataset.py --root <data> --out train_audio_lengths.csv
```

Ембедінги Perch для дистиляції (потрібні TensorFlow і модель Perch v2):
```
python src/perch.py --root <data> --perch-dir <папка Perch SavedModel> --out <teacher_dir>
```

Тренування. Без `--config` береться `TrainConfig` за замовчуванням.

```
python src/train.py --data-root <data> --folds 0 1 2 3 4
python src/train.py --data-root <data> --folds all --config my_run.json
```
Приклад `my_run.json` для дистиляції:
```json
{"run_name": "distill", "epochs": 10, "grid_hop": 80000, "distill_weight": 1.0, "teacher_dir": "<teacher_dir>"}
```

Сабміт однією моделлю або ансамблем:
```
python src/inference.py --data-root <data> --ckpt runs/a/all/last.pt runs/b/all/last.pt --out submission.csv
```

На Kaggle те саме роблять `notebooks/train_kaggle.ipynb` і `notebooks/inference_kaggle.ipynb`.

## Примітки

- `python src/perch.py` перенесено з ноутбука, яким ембедінги реально рахувались на Kaggle. З терміналу цю команду не запускала.
