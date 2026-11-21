# Spatially-Adaptive Flow & Bridge Matching для быстрого инпейнтинга

Проект курса «Генеративные модели компьютерного зрения». В сценарии автомодерации на вход подаются изображение и маска оверлея. Нужно восстановить исходное содержимое под полупрозрачным водяным знаком или плотным текстом с небольшой задержкой и сохранить пиксели за пределами маски.

На первом этапе собираем данные, фиксируем протокол оценки и сравниваем четыре предобученных бейзлайна. На втором проверим, даёт ли пространственное распределение шума выигрыш по качеству при том же числе вызовов сети. Требования к защите и отчёту описаны в [howto.md](howto.md).

## Данные

| Набор | Что используем | Источник |
| --- | --- | --- |
| CLWD | Парные изображения, маска водяного знака и карта непрозрачности при наличии. | [WDNet](https://github.com/MRUIL/WDNet) |
| OTR | Парные изображения с синтетически нанесённым текстом. Маска строится по точному отличию от чистого PNG. Срезы `OTR_hard` и `OTR_easy` оцениваем отдельно. | [OTR](https://huggingface.co/datasets/cyberagent/OTR) |
| Visible Watermark PITA | Размеченные прямоугольники для визуальной проверки. Чистые эталоны не опубликованы. | [Visible Watermark PITA](https://huggingface.co/datasets/bastienp/visible-watermark-pita) |
| Синтетика объявлений | Кириллические оверлеи с разной непрозрачностью поверх разрешённых фото объявлений, с точной маской и чистым эталоном. Правила Avito Demand Prediction ограничивают использование конкурсных файлов целями соревнования. | [Правила Avito Demand Prediction](https://www.kaggle.com/competitions/avito-demand-prediction/rules) |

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
python data/prepare.py otr --split OTR_hard --limit 24 --output data/prepared/OTR_hard
python data/prepare.py otr --split OTR_easy --limit 24 --output data/prepared/OTR_easy
python data/prepare.py pita --limit 12 --output data/prepared/pita
python data/prepare.py clwd --download --split test --limit 24 --output data/prepared/clwd
python data/prepare.py avito --source /path/to/allowed-listing-photos --font /path/to/cyrillic.ttf \
  --limit 24 --output data/prepared/avito
```

Для CLWD нужен системный `bsdtar`. Опция `--source` принимает распакованный корень CLWD, локальный Parquet для OTR/PITA или папку либо ZIP с фотографиями для синтетики объявлений. `--limit` ограничивает объём подготовки. Для быстрой проверки формата есть `python data/prepare.py smoke --limit 8 --output data/prepared/smoke`.

### Бейзлайны

| Модель | Предобученная версия | Параметры по умолчанию |
| --- | --- | --- |
| LaMa | [Big LaMa, TorchScript](https://github.com/enesmsahin/simple-lama-inpainting/releases/tag/v0.1.0), [статья](https://arxiv.org/abs/2109.07161) | FP32, один проход |
| SDXL-Inpainting | [SDXL 1.0 Inpainting 0.1](https://huggingface.co/diffusers/stable-diffusion-xl-1.0-inpainting-0.1) | FP16, 20 шагов планировщика, strength 0.99, CFG 8 |
| BrushNet | [Segmentation-mask BrushNet](https://huggingface.co/spaces/TencentARC/BrushNet/tree/main/data/ckpt/segmentation_mask_brushnet_ckpt) + [SD 1.5](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5), [статья](https://arxiv.org/abs/2403.06976) | FP16, 50 шагов UniPC, CFG 7.5 |
| SDXL-Turbo | [SDXL-Turbo](https://huggingface.co/stabilityai/sdxl-turbo) через SDXL inpainting pipeline с 4-канальным UNet | FP16, 4 шага, strength 1, CFG 0 |

Три диффузионных бейзлайна получают одну и ту же текстовую подсказку `natural photo, clean background`. Turbo использует штатный inpainting-режим с подстановкой известных латентов на каждом шаге. Для всех методов длинная сторона модели составляет 512 px, пропорции изображения сохраняются. После инференса предсказание приводится к исходному размеру и вклеивается по исходной маске.

```bash
manifest=data/prepared/OTR_hard/manifest.jsonl
for model in lama sdxl-inpaint sdxl-turbo; do
  CUDA_VISIBLE_DEVICES=0 python -m src.baselines.run --model "$model" \
    --manifest "$manifest" --output "runs/OTR_hard/$model"
done
```

BrushNet использует официальный форк Diffusers. Инструкции для отдельного окружения приведены ниже.

### Оценка

```bash
python -m src.eval --manifest "$manifest" --output runs/OTR_hard/input.json
for model in lama sdxl-inpaint brushnet sdxl-turbo; do
  python -m src.eval --manifest "$manifest" --predictions "runs/OTR_hard/$model" \
    --output "runs/OTR_hard/$model/metrics.json"
done
```

- Основные метрики для решения об улучшении качества — PSNR и MAE внутри маски. PSNR вычисляется из среднего MSE по изображениям, каждое изображение имеет одинаковый вес.
- PSNR, SSIM и LPIPS AlexNet на полном изображении измеряются в исходном разрешении. Для небольших масок глобальные метрики часто близки к результату на водяном знаке без обработки. В отчёте сравниваем их с оценкой входа.
- Время считаем по одному изображению после прогрева, с CUDA-синхронизацией. Замер включает подготовку PIL-изображения для модели, сам инференс, обратное масштабирование и вклейку. Загрузка весов, чтение и запись файлов и оценка качества выполняются вне таймера. Сохраняются настройки прогона и время по каждому изображению.
- В лабораторном протоколе маска известна заранее. Для оценки автомодерации целиком нужно отдельно измерить качество детекции маски и задержку всего конвейера.

## План исследования

1. **Бейзлайны.** Сравнить качество и p50/p95 на одинаковых срезах данных. Сохранить ошибки внутри и снаружи маски и рассмотреть случаи с мелким текстом, высокой непрозрачностью и фактурным фоном.
2. **Глобальный мост.** Сопоставить испорченное и чистое изображение парной моделью с одним графиком шума. Зафиксировать архитектуру, сплиты, seed, параметры обучения и интегратор. [Flow Matching](https://arxiv.org/abs/2210.02747), [DSBM](https://arxiv.org/abs/2303.16852), [I²SB](https://proceedings.mlr.press/v202/liu23ai.html)
3. **Пространственный мост.** Проверить график амплитуды шума `σ(t, x) = g(t) · a(x)`, где `a(x)` — карта по пространственной сетке, полученная из входного изображения и маски. `g(t)` обращается в ноль на концах траектории. Отдельно проверить, помогает ли карта восстанавливать просвечивающую текстуру при малом числе шагов. Пространственные графики уже исследовались для диффузионного инпейнтинга. Наша проверка сфокусирована на парном мосте для видимых оверлеев и ограничении по задержке. [RAD](https://openaccess.thecvf.com/content/CVPR2025/html/Kim_RAD_Region-Aware_Diffusion_Models_for_Image_Inpainting_CVPR_2025_paper.html)
4. **Сравнение.** Построить зависимость качества от числа шагов и задержки. Для сравнения глобальной и пространственной конфигураций сохранить одинаковые данные и вычислительный бюджет. Подбирать параметры на валидации, финальную оценку проводить на неизменяемых тестовых сплитах.
