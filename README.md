# Spatially-Adaptive Flow & Bridge Matching для быстрого инпейнтинга

Проект курса «Генеративные модели компьютерного зрения». В сценарии автомодерации на вход подаются изображение и маска оверлея. Нужно восстановить исходное содержимое под полупрозрачным водяным знаком или плотным текстом с небольшой задержкой и сохранить пиксели за пределами маски.

На первом этапе собираем данные, фиксируем протокол оценки и сравниваем четыре предобученных бейзлайна. На втором проверим, даёт ли пространственное распределение шума выигрыш по качеству при том же числе вызовов сети. Требования к защите и отчёту описаны в [howto.md](howto.md).

## Данные

| Набор | Что используем | Источник |
| --- | --- | --- |
| CLWD | Парные изображения, маска водяного знака и карта непрозрачности при наличии. | [WDNet](https://github.com/MRUIL/WDNet) |
| OTR | Парные изображения с синтетически нанесённым текстом. Маска строится по точному отличию от чистого PNG. Срезы `OTR_hard` и `OTR_easy` оцениваем отдельно. | [OTR](https://huggingface.co/datasets/cyberagent/OTR) |
| Visible Watermark PITA | Размеченные прямоугольники для визуальной проверки. Чистые эталоны не опубликованы. | [Visible Watermark PITA](https://huggingface.co/datasets/bastienp/visible-watermark-pita) |
| ABO-RU | Товарные фото Amazon.com из Amazon Berkeley Objects обрезаны, приведены к 512 × 512 и дополнены кириллическим текстом. Скрипт также принимает разрешённые фото объявлений. Правила Avito Demand Prediction ограничивают использование конкурсных файлов целями соревнования. | [ABO](https://amazon-berkeley-objects.s3.amazonaws.com/index.html), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), [правила Avito Demand Prediction](https://www.kaggle.com/competitions/avito-demand-prediction/rules) |

Подготовка сохраняет PNG и `manifest.jsonl`. Строка содержит уникальный `id`, `dataset`, `split`, `source_id` и пути `input`, `target`, `mask`. Относительные пути считаются от папки манифеста. Белый пиксель в `mask` обозначает зону восстановления, `target: null` обозначает отсутствие эталона. Поле `alpha` хранит карту непрозрачности, если она доступна. Данные, веса и PNG с предсказаниями лежат вне Git.

## Запуск

Python 3.12. Установите CUDA-сборку PyTorch, подходящую вашей машине. На A100 использовали сборку cu126.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt
```

```bash
python data/prepare.py otr --viewer --split OTR_hard --limit 24 --output data/prepared/otr-hard-24
python data/prepare.py otr --viewer --split OTR_easy --limit 24 --output data/prepared/otr-easy-24
python data/prepare.py pita --viewer --limit 12 --output data/prepared/pita
python data/prepare.py clwd --download --split test --limit 24 --output data/prepared/clwd-test-24
python data/prepare.py avito --download --font /path/to/DejaVuSans.ttf \
  --limit 24 --output data/prepared/abo-ru-dejavu
```

Для CLWD нужен системный `bsdtar`. Для своих фото с кириллическим оверлеем укажите `avito --source /path/to/allowed-listing-photos` с папкой или ZIP и шрифтом с кириллицей. `--source` также принимает распакованный корень CLWD или локальный Parquet для OTR/PITA. `--viewer` быстро забирает начало сплита, пропуская пустые маски. Для полной подготовки через Parquet опустите `--viewer` и `--limit`. Для быстрой проверки формата есть `python data/prepare.py smoke --limit 8 --output data/prepared/smoke`.

Для ABO-RU в пилоте использован DejaVu Sans 2.37. Контрольная сумма файла шрифта записана с результатами. Состав общего манифеста соответствует порядку ниже.

```bash
python - <<'PY'
import json
from pathlib import Path

root = Path("data/prepared")
subsets = ("otr-hard-24", "otr-easy-24", "clwd-test-24", "abo-ru-dejavu", "pita")
with (root / "benchmark.jsonl").open("w", encoding="utf-8") as output:
    for subset in subsets:
        for line in (root / subset / "manifest.jsonl").read_text().splitlines():
            sample = json.loads(line)
            for field in ("input", "target", "mask", "alpha"):
                if sample.get(field):
                    sample[field] = str(Path(subset) / sample[field])
            output.write(json.dumps(sample, ensure_ascii=False) + "\n")
PY
```

### Бейзлайны

| Модель | Предобученная версия | Параметры по умолчанию |
| --- | --- | --- |
| LaMa | [Big LaMa, TorchScript](https://github.com/enesmsahin/simple-lama-inpainting/releases/tag/v0.1.0), [статья](https://arxiv.org/abs/2109.07161) | FP32, один проход |
| SDXL-Inpainting | [SDXL 1.0 Inpainting 0.1](https://huggingface.co/diffusers/stable-diffusion-xl-1.0-inpainting-0.1) | FP16, 20 запрошенных шагов Euler, 19 фактических при strength 0.99, CFG 8 |
| BrushNet | [Segmentation-mask BrushNet](https://huggingface.co/spaces/TencentARC/BrushNet/tree/main/data/ckpt/segmentation_mask_brushnet_ckpt) + [SD 1.5](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5), [статья](https://arxiv.org/abs/2403.06976) | FP16, 50 шагов UniPC, CFG 7.5 |
| SDXL-Turbo | [SDXL-Turbo](https://huggingface.co/stabilityai/sdxl-turbo) через SDXL inpainting pipeline с 4-канальным UNet | FP16, 4 шага, strength 1, CFG 0 |

Три диффузионных бейзлайна получают одну и ту же текстовую подсказку `natural photo, clean background`. Turbo использует штатный inpainting-режим с подстановкой известных латентов на каждом шаге. Для всех методов длинная сторона модели составляет 512 px, пропорции сохраняются, а короткая сторона дополняется до кратности 64. После инференса предсказание приводится к исходному размеру и вклеивается по исходной маске.

```bash
manifest=data/prepared/benchmark.jsonl
for model in lama sdxl-inpaint sdxl-turbo; do
  CUDA_VISIBLE_DEVICES=0 python -m src.baselines.run --model "$model" \
    --manifest "$manifest" --output "runs/benchmark/$model"
done
```

BrushNet использует официальный форк Diffusers и совместимые версии зависимостей. Помещаем их в отдельную папку и подключаем только для этого запуска. Выходной фильтр базовой SD 1.5 отключён в офлайн-оценке, чтобы считать качество восстановленных пикселей. В первом прогоне он занулял часть предсказаний.

```bash
git clone https://github.com/TencentARC/BrushNet.git .cache/BrushNet
git -C .cache/BrushNet checkout 0f9d9e54ca85c40a11a8f0504b4b5b2e7e8fd14d
python -m pip install --target .cache/brush-deps --no-deps \
  transformers==4.40.2 tokenizers==0.19.1 huggingface_hub==0.25.2 accelerate==0.31.0
PYTHONPATH="$PWD/.cache/BrushNet/src:$PWD/.cache/brush-deps" CUDA_VISIBLE_DEVICES=1 \
  python -m src.baselines.run --model brushnet \
  --manifest "$manifest" --output runs/benchmark/brushnet
```

### Оценка

```bash
for subset in otr-hard-24 otr-easy-24 clwd-test-24 abo-ru-dejavu pita; do
  manifest="data/prepared/$subset/manifest.jsonl"
  python -m src.eval --manifest "$manifest" --output "runs/metrics/$subset/input.json"
  for model in lama sdxl-inpaint brushnet sdxl-turbo; do
    python -m src.eval --manifest "$manifest" --predictions "runs/benchmark/$model" \
      --output "runs/metrics/$subset/$model.json"
  done
done
```

- Основные метрики для решения об улучшении качества — PSNR и MAE внутри маски. PSNR вычисляется из среднего MSE по изображениям, каждое изображение имеет одинаковый вес.
- PSNR, SSIM и LPIPS AlexNet на полном изображении измеряются в исходном разрешении. Для небольших масок глобальные метрики часто близки к результату на водяном знаке без обработки. В отчёте сравниваем их с оценкой входа.
- Время считаем по одному изображению после прогрева, с CUDA-синхронизацией. Замер включает подготовку PIL-изображения для модели, сам инференс, обратное масштабирование и вклейку. Загрузка весов, чтение и запись файлов и оценка качества выполняются вне таймера. Сохраняются настройки прогона и время по каждому изображению.
- В лабораторном протоколе маска известна заранее. Для оценки автомодерации целиком нужно отдельно измерить качество детекции маски и задержку всего конвейера.

## Результаты пилота

21 ноября 2026 года четыре модели обработали одну и ту же выборку из 108 изображений на двух A100-SXM4-80GB. Четыре парных среза содержат по 24 примера. Для 12 изображений PITA есть предсказания и замеры времени. Во всех 432 предсказаниях пиксели за пределами маски совпали со входом побайтно.

| Метод | OTR hard, дБ | OTR easy, дБ | CLWD, дБ | ABO-RU, дБ | OTR hard p50 / p95, мс |
| --- | ---: | ---: | ---: | ---: | ---: |
| Вход | 6,98 | 8,37 | 14,73 | 10,84 | — |
| LaMa | **20,98** | **18,89** | **17,81** | **20,91** | **26,6 / 27,4** |
| SDXL-Inpainting | 9,24 | 12,01 | 11,69 | 8,88 | 1153,9 / 1253,3 |
| BrushNet | 8,47 | 12,03 | 10,00 | 5,94 | 2051,3 / 2059,9 |
| SDXL-Turbo | 9,78 | 11,01 | 13,56 | 10,72 | 384,4 / 389,5 |

Качество в таблице — PSNR внутри маски. LaMa лидирует и по LPIPS на полном кадре во всех четырёх парных срезах. На CLWD прирост LaMa относительно входа составил 3,08 дБ внутри маски. Все три диффузионных бейзлайна получили меньший PSNR внутри маски, чем вход, на CLWD и ABO-RU. При известных масках и точном эталоне эти результаты задают для нового метода сильную планку по сохранению деталей и скорости.

Медиана LaMa по парным срезам составила 22,8–35,4 мс. На OTR easy с переменными размерами p95 достиг 1488 мс при прогреве одним кадром. В отдельном повторе с загруженной моделью первый проход дал p95 1554 мс, второй проход по тем же изображениям — 36,8 мс. Основная таблица и JSON используют общий для моделей протокол с прогревом на одном кадре.

Полные метрики, исходные ID, версии весов и замеры каждого изображения находятся в [results/baselines.json](results/baselines.json). Интерпретация и план следующего эксперимента собраны в [PDF-отчёте](output/pdf/phase-1.pdf).

## План исследования

1. **Бейзлайны.** Сравнить качество и p50/p95 на одинаковых срезах данных. Сохранить ошибки внутри и снаружи маски и рассмотреть случаи с мелким текстом, высокой непрозрачностью и фактурным фоном.
2. **Глобальный мост.** Сопоставить испорченное и чистое изображение парной моделью с одним графиком шума. Зафиксировать архитектуру, сплиты, seed, параметры обучения и интегратор. [Flow Matching](https://arxiv.org/abs/2210.02747), [DSBM](https://arxiv.org/abs/2303.16852), [I²SB](https://proceedings.mlr.press/v202/liu23ai.html)
3. **Пространственный мост.** Проверить график амплитуды шума `σ(t, x) = g(t) · a(x)`, где `a(x)` — карта по пространственной сетке, полученная из входного изображения и маски. `g(t)` обращается в ноль на концах траектории. Отдельно проверить, помогает ли карта восстанавливать просвечивающую текстуру при малом числе шагов. Пространственные графики уже исследовались для диффузионного инпейнтинга. Наша проверка сфокусирована на парном мосте для видимых оверлеев и ограничении по задержке. [RAD](https://openaccess.thecvf.com/content/CVPR2025/papers/Kim_RAD_Region-Aware_Diffusion_Models_for_Image_Inpainting_CVPR_2025_paper.pdf)
4. **Сравнение.** Построить зависимость качества от числа шагов и задержки. Для сравнения глобальной и пространственной конфигураций сохранить одинаковые данные и вычислительный бюджет. Подбирать параметры на валидации, финальную оценку проводить на неизменяемых тестовых сплитах.



## Результаты дообучения I²SB и LBM — 7 декабря 2026

Обе модели прошли по 1000 обновлений с effective batch 8 на одном наборе CLWD/OTR.
Завершены 53 оценки: 29 на тесте и 24 на валидации. Для каждой модели измерены
1/2/4/8/16/32 шага до и после адаптации; четыре бейзлайна повторно оценены на той
же восстановленной тестовой выборке. FLUX и пространственные абляции отложены.

| Модель | Masked PSNR, дБ ↑ | LPIPS ↓ | p50, мс ↓ |
| --- | ---: | ---: | ---: |
| LaMa | 19,433 | 0,02852 | 26,6 |
| LBM после адаптации, 1 шаг | 18,105 | 0,02201 | 147,3 |
| I²SB после адаптации, 1 шаг | 22,173 | 0,01880 | 230,5 |
| I²SB после адаптации, 4 шага | 21,576 | 0,01692 | 907,5 |

I²SB с одним шагом даёт максимальный masked PSNR среди завершённых прогонов;
LaMa быстрее. LBM улучшился относительно исходных весов relighting, но его
masked PSNR остался ниже LaMa. У обеих адаптированных моделей дополнительные
шаги не улучшают masked PSNR. I²SB с четырьмя шагами показан отдельно из-за
минимального LPIPS; полные симметричные таблицы находятся в отчёте.

- [Полный отчёт: все шаги, до/после, интервалы и стоимость обучения](results/comparison-20261207/REPORT.md).
- [Машиночитаемые результаты и срезы по датасетам](results/comparison-20261207/results.json).
- [Протокол, ограничения сравнения и воспроизведение](EXPERIMENTS.md).

Качество считается на 96 парных изображениях, задержка — на 108 с учётом PITA.
Разрешение входа: длинная сторона 512; seed 42; один прогрев на первом изображении.
Старые результаты пилота выше сохранены отдельно. У ABO-RU есть небольшое отличие
восстановленных пикселей от пилота; все новые прогоны используют идентичную копию.
Один seed и короткий бюджет не устанавливают сходимость или универсальное
превосходство архитектуры. Следующий исследовательский этап — пространственные
абляции с контролем архитектуры, инициализации и бюджета.
