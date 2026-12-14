# Воспроизведение сравнения I²SB и LBM

Полные таблицы, графики и выводы находятся в [итоговом отчёте](../../results/sota/sota_comparison/REPORT.md). Здесь — команды и границы воспроизводимости. Исходный протокол бейзлайнов в основной ветке сохранён: `data/prepare.py`, `src/baselines/run.py`, `src/eval.py` и `results/baselines.json`.

## Структура и рабочий каталог

Все команды ниже выполняются **из корня репозитория**, не из `output/sota/`.

| Каталог | Назначение |
| --- | --- |
| `src/sota/` | Адаптеры I²SB/LBM, обучение, оценка, единый runner, сборка отчёта |
| `scripts/sota/` | Установка окружения, получение и конвертация весов, восстановление теста |
| `data/sota/` | Подготовка train/validation и фиксированные ID/хеши выборок |
| `configs/sota/` | Общий протокол и настройки обучения каждой модели |
| `tests/sota/` | Проверки протокола, данных, повторного использования результатов и совместимости весов |
| `output/sota/` | Эта инструкция по запуску |
| `results/sota/sota_comparison/` | Полный отчёт, исходные замеры, происхождение эксперимента и графики |
| `results/sota/preparation/` | Локальные сведения о скачанных весах; создаются скриптами, исключены из Git |
| `runs/sota/repeat/` | Новые checkpoint, логи и оценки повторного эксперимента; исключены из Git |

Общие бейзлайны и метрики остаются в `src/baselines/` и `src/eval.py`.
Чтобы только прочитать или пересобрать результаты, достаточно следующего CPU-сценария. Скачивание данных и GPU-этапы нужны только для нового эксперимента.

## Что хранится в Git

- `configs/sota/comparison.json`: общий протокол, список моделей и шагов. `configs/sota/short/*.json`: настройки каждого обучения; конвертер весов их не меняет.
- `data/sota/splits/bridges-20261207.jsonl`: точный порядок ID и хеши декодированных чистых изображений для train/validation/test. Подготовка данных останавливается при расхождении.
- `results/sota/sota_comparison/experiment.json`: происхождение весов, параметры 53 оценок, краткая история выбора checkpoint, затраты обучения и SHA256 четырёх checkpoint. Исторические хеши кода и manifest описывают оригинальные файлы до рефакторинга; `source_commit` связывает их с исходной версией.
- `measurements.jsonl`: 4668 исходных записей по изображениям, каждая привязана к прогону. Единственный источник чисел для таблиц, интервалов и графиков.
- `REPORT.md`, `quality_latency.svg`, `quality_steps.svg`: производные представления, обновляются генератором.

Логи запуска, промежуточные агрегаты, изображения, датасеты, vendor-код и веса в Git не включаются. Старый пилот `results/baselines.json` остаётся отдельным историческим результатом; новые измерения бейзлайнов входят в общий отчёт.

## Пересобрать отчёт без GPU

Python 3.12, из корня репозитория:

```bash
python3.12 -m venv .venv-report
.venv-report/bin/python -m pip install -r requirements-report.txt
.venv-report/bin/python -m pytest -q
.venv-report/bin/python -m src.sota.report
# При необходимости получить все агрегаты с полной точностью:
.venv-report/bin/python -m src.sota.report --output /tmp/bridge-report \
  --metrics-json /tmp/bridge-metrics.json
```

Пересборка не запускает модели, не требует скачивания весов и не меняет измерения. Проверяются комплектность прогонов, уникальность и соответствие ID, общий порядок теста и неизменность пикселей вне маски.

## Подготовить окружение и данные для повторного эксперимента

Linux, Python 3.12, CUDA-драйвер, совместимый с PyTorch cu126; системная `libarchive` (Ubuntu: пакет `libarchive13`). Для LBM нужна A100 80 GB: зафиксированный пик выделенной памяти — около 57 GB. I²SB — около 39 GB. Предусмотреть не менее 200 GB свободного диска для данных, исходных весов, двух наборов optimizer/checkpoint и повторных результатов.

```bash
bash scripts/sota/bootstrap.sh
source .venv/bin/activate
python scripts/sota/fetch_assets.py
python scripts/sota/fetch_ready_sota.py
python scripts/sota/convert_ready_sota.py
python data/sota/prepare_training.py
python scripts/sota/restore_pilot.py
python scripts/sota/prepare_baselines.py
```

`bootstrap.sh` создаёт самостоятельное окружение, устанавливает закреплённые версии из requirements, проверяет зависимости и извлекает закреплённые vendor-коммиты. Общие site-packages другой среды не подключаются. Для BrushNet сохраняется отдельный набор зависимостей: его официальный fork diffusers несовместим с основной версией. Для синтетики ABO-RU автоматически готовятся Pillow 11.3.0 и DejaVu Sans 2.37 с проверкой SHA256; остальная оценка использует Pillow 13.0.0.

Загрузка CLWD использует официальный Google Drive archive; OTR — закреплённый Parquet revision. Восстановление пилота проверяет исторические source ID и порядок, затем фиксированный список ID/хешей и SHA256 всех восстановленных input/target/mask/alpha-файлов из эксперимента. Viewer OTR/PITA также проверяет revision; если сервис обновился, скрипт остановится вместо незаметной замены теста. Для повторного запуска после такого изменения потребуется восстановить исходные изображения из хранилища эксперимента или закреплённого Parquet, не менять frozen split. ABO-RU использует публичные изображения ABO и фиксированный рецепт оверлеев, а не оригинальные Avito-фотографии.

Официальные исходные checkpoint проверяются по SHA256 до конвертации. LBM — опубликованные веса relighting (перенос между задачами); I²SB — EMA checkpoint inpaint-freeform1020, pretrained resolution 256. Обе модели оцениваются при 512. Повторный запуск конвертера поверх существующих wrapped checkpoint запрещён; существующие веса можно использовать напрямую.

## Повторить обучение и все измерения

Сначала проверить команды без запуска GPU:

```bash
python -m src.sota.run --output runs/sota/repeat --dry-run
```

Полный цикл:

```bash
python -m src.sota.run --output runs/sota/repeat --gpu 0
```

Единый runner последовательно выполняет 29 оценок исходных весов/бейзлайнов/валидации, два обучения и 24 оценки адаптированных весов. Каждый bridge оценивается при **1, 2, 4, 8, 16, 32** шагах и до, и после обучения. Обучение — **1000 optimizer updates**, batch 8; это отдельный параметр от шагов инференса. Выбор лучшего checkpoint — на фиксированной validation-выборке при 4 шагах. Финальные кривые строятся на всех шести значениях, без выбора по тесту.

Для удобства аудита runner использует одну карту последовательно; исходные два обучения выполнялись одновременно на разных A100. Это не меняет бюджет каждого обучения. Все latency-прогоны идут последовательно и не пересекаются с обучением. Перед запуском проверяется отсутствие нагрузки на всех GPU; чужие процессы не останавливаются.

Этапы доступны отдельно:

```bash
python -m src.sota.run --output runs/sota/repeat --stage pretrained --gpu 0
python -m src.sota.run --output runs/sota/repeat --stage train --gpu 0
python -m src.sota.run --output runs/sota/repeat --stage finetuned --gpu 0
python -m src.sota.collect --runs-root runs/sota/repeat --output results/sota/repeat
python -m src.sota.report --input results/sota/repeat
```

Повторная оценка переиспользуется только при совпадении хешей кода, входных файлов, весов, параметров и версий библиотек. Незавершённый или несовместимый output требует нового каталога; старые измерения не затираются. Resume обучения проверяет конфигурацию, исходные веса, manifests и код; записи логов после последнего атомарного checkpoint отбрасываются перед повтором update.

## Запустить отдельную модель

После подготовки данных и исходных весов можно дообучить только одну модель:

```bash
CUDA_VISIBLE_DEVICES=0 python -m src.sota.train \
  --config configs/sota/short/lbm.json --output runs/sota/lbm
CUDA_VISIBLE_DEVICES=1 python -m src.sota.train \
  --config configs/sota/short/i2sb.json --output runs/sota/i2sb
```

Эти команды независимы от общего runner. Для возобновления прерванного обучения добавить `--resume` с теми же config и output; необходим `latest.pt`. Для нового эксперимента указать новый output. Нельзя запускать измерение задержки параллельно с обучением.

Пример сравнения одной модели до и после обучения при одном шаге:

```bash
CUDA_VISIBLE_DEVICES=0 python -m src.sota.evaluate \
  --method sota --checkpoint weights/ready-wrapped/i2sb.pt \
  --manifest data/prepared/pilot-restored/benchmark.jsonl \
  --output runs/sota/i2sb-before-nfe1 \
  --steps 1 --size 512 --seed 42 --seed-mode fixed \
  --warmup 1 --warmup-mode first-image --no-png
CUDA_VISIBLE_DEVICES=0 python -m src.sota.evaluate \
  --method sota --checkpoint runs/sota/i2sb/best.pt \
  --manifest data/prepared/pilot-restored/benchmark.jsonl \
  --output runs/sota/i2sb-after-nfe1 \
  --steps 1 --size 512 --seed 42 --seed-mode fixed \
  --warmup 1 --warmup-mode first-image --no-png
```

Для LBM заменить checkpoint. Для кривой повторить с `--steps 1/2/4/8/16/32`, каждый раз указывая отдельный output; автоматическое выполнение всех точек делает общий runner.

Обучение сохраняет `config.json`, `train.jsonl`, `validation.jsonl`, `best.pt`, `latest.pt` и маркер завершения. Оценка сохраняет `run.json`, `per_image.jsonl`, `metrics.json` и `COMPLETE`. `collect` собирает полный повтор в два исходных артефакта, а `report` строит таблицы и оба графика. Коллектор ожидает весь цикл из 53 оценок; отдельные оценки можно читать непосредственно в их `metrics.json`.

## Проверки и типовые причины остановки

```bash
python -m pytest tests/sota -q
bash -n scripts/sota/bootstrap.sh
```

- **GPU заняты:** дождаться освобождения; runner не останавливает чужие процессы.
- **Изменились ID, порядок или хеши изображений:** проверить исходные данные, revision и способ восстановления; фиксированную выборку не перезаписывать.
- **Output незавершён или отличается fingerprint:** для оценки использовать новый каталог; для обучения с подходящим `latest.pt` — `--resume`.
- **Конвертированные веса уже существуют:** повторная конвертация не нужна; использовать готовые `weights/ready-wrapped/*.pt`.
- **После переноса каталогов не совпадают хеши кода:** старые маркеры завершения не переносятся в новый запуск. Исторический checkpoint можно оценить явно по его пути после проверки SHA256.

## Что воспроизводится и с какими ограничениями

**Отчёт:** полностью пересчитывается из включённых данных без GPU. **Процедура:** закреплены данные, порядок, настройки, начальные веса, версии основных библиотек и vendor-коммиты. Полный фактический `pip freeze` нового окружения записывается локально в `.cache/environment.txt`; транзитивные пакеты не являются полным lockfile.

**Точная повторная оценка исторических адаптированных весов:** требует оригинальных `runs/short/lbm/best.pt` и `runs/short/i2sb/best.pt` из хранилища эксперимента; публичной ссылки на них пока нет. Их размеры и SHA256 находятся в `experiment.json`. После копирования проверять SHA256 и запускать `src.sota.evaluate --checkpoint ...` с параметрами общего протокола. Новое обучение по тому же рецепту не заменяет проверку идентичности исторического checkpoint.

CUDA/BF16 и один seed не дают гарантии побитового совпадения обучения. Задержки зависят от GPU, драйвера, фоновой нагрузки и прогрева. При сравнении повторного запуска нужно сохранять новый комплект результатов, не редактировать исторические измерения.
