# I²SB и LBM: готовые веса и короткое дообучение

Эксперимент 7 декабря 2026 года. Источник чисел — `measurements.jsonl`; настройки, происхождение весов и стоимость обучения — `experiment.json`. Этот файл и графики генерируются командой из [инструкции](../../../output/sota/README.md).

## Протокол

Общий тест: 108 изображений в фиксированном порядке; качество на 96 парных примерах, задержка на 108 с учётом PITA. Длинная сторона 512, batch 1, seed 42 перед каждым изображением, один прогрев на первом изображении. A100-SXM4-80GB; измерения задержки выполнялись последовательно и не пересекались с обучением.

Masked PSNR = −10 log10(mean(masked MSE)): сначала средняя квадратичная ошибка внутри маски для каждого изображения, затем среднее по изображениям. Выше — лучше. LPIPS AlexNet считается на полном исходном кадре; ниже — лучше. p50/p95 — медиана и 95-й процентиль задержки одного изображения. Таймер включает подготовку PIL, инференс, масштабирование и вклейку; исключает загрузку весов, файловый ввод/вывод и вычисление метрик.

## Тестовые результаты

| Этап | Метод | Шаги | Masked PSNR, дБ ↑ | LPIPS ↓ | p50, мс | p95, мс |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| до | brushnet | 50 | 8.627 | 0.08014 | 2059.498 | 2075.278 |
| до | i2sb | 1 | 20.709 | 0.02664 | 230.857 | 237.604 |
| до | i2sb | 2 | 20.822 | 0.02436 | 456.085 | 462.967 |
| до | i2sb | 4 | 20.366 | 0.02355 | 907.585 | 914.719 |
| до | i2sb | 8 | 19.828 | 0.02367 | 1811.067 | 1818.742 |
| до | i2sb | 16 | 19.434 | 0.02419 | 3614.886 | 3622.962 |
| до | i2sb | 32 | 19.198 | 0.02466 | 7225.527 | 7235.480 |
| до | input | — | 9.372 | 0.07580 | — | — |
| до | lama | — | 19.433 | 0.02852 | 26.636 | 71.553 |
| до | lbm | 1 | 9.776 | 0.07257 | 146.627 | 160.075 |
| до | lbm | 2 | 9.652 | 0.07305 | 219.537 | 230.724 |
| до | lbm | 4 | 9.557 | 0.07360 | 352.847 | 371.469 |
| до | lbm | 8 | 9.666 | 0.07268 | 598.831 | 620.307 |
| до | lbm | 16 | 9.731 | 0.07214 | 1147.684 | 1181.975 |
| до | lbm | 32 | 9.788 | 0.07171 | 2209.564 | 2266.920 |
| до | sdxl-inpaint | 20 | 10.258 | 0.06984 | 1122.607 | 1153.204 |
| до | sdxl-turbo | 4 | 11.056 | 0.06954 | 388.158 | 398.447 |
| после | i2sb | 1 | 22.173 | 0.01880 | 230.474 | 237.232 |
| после | i2sb | 2 | 22.132 | 0.01713 | 456.221 | 463.039 |
| после | i2sb | 4 | 21.576 | 0.01692 | 907.547 | 914.427 |
| после | i2sb | 8 | 20.979 | 0.01720 | 1810.573 | 1817.930 |
| после | i2sb | 16 | 20.571 | 0.01773 | 3617.882 | 3627.355 |
| после | i2sb | 32 | 20.329 | 0.01817 | 7224.628 | 7242.620 |
| после | lbm | 1 | 18.105 | 0.02201 | 147.291 | 163.511 |
| после | lbm | 2 | 16.959 | 0.02656 | 218.471 | 236.703 |
| после | lbm | 4 | 16.256 | 0.02993 | 339.962 | 359.280 |
| после | lbm | 8 | 16.155 | 0.03200 | 601.152 | 628.102 |
| после | lbm | 16 | 16.014 | 0.03350 | 1130.287 | 1159.813 |
| после | lbm | 32 | 15.923 | 0.03445 | 2130.312 | 2191.330 |

![Качество и задержка](quality_latency.svg)

![Качество и число шагов](quality_steps.svg)

## Изменение качества после обучения

Парный bootstrap, 2000 повторов, seed 42; повторные оверлеи одного чистого изображения объединены по его хешу. Интервалы отражают выборку тестовых изображений, не вариативность обучения.

| Модель | Шаги | Δ masked PSNR, дБ | 95% интервал |
| --- | ---: | ---: | --- |
| lbm | 1 | +8.329 | [+7.465, +9.249] |
| lbm | 2 | +7.307 | [+6.500, +8.152] |
| lbm | 4 | +6.699 | [+5.927, +7.516] |
| lbm | 8 | +6.489 | [+5.745, +7.266] |
| lbm | 16 | +6.283 | [+5.552, +7.024] |
| lbm | 32 | +6.134 | [+5.406, +6.851] |
| i2sb | 1 | +1.464 | [+0.901, +2.138] |
| i2sb | 2 | +1.310 | [+0.785, +1.945] |
| i2sb | 4 | +1.210 | [+0.738, +1.760] |
| i2sb | 8 | +1.151 | [+0.724, +1.658] |
| i2sb | 16 | +1.138 | [+0.728, +1.632] |
| i2sb | 32 | +1.131 | [+0.736, +1.607] |

## Сопоставление с LaMa

LaMa — сильнейший бейзлайн по masked PSNR в этом повторном замере. Ниже один шаг у обеих bridge-моделей, до и после обучения. Δ — относительно LaMa; отношение p50 больше 1 означает более медленный инференс.

| Модель | Этап | Δ PSNR к LaMa, дБ | Δ LPIPS к LaMa | p50 / LaMa |
| --- | --- | ---: | ---: | ---: |
| lbm | до | -9.657 | +0.04405 | 5.50× |
| lbm | после | -1.328 | -0.00651 | 5.53× |
| i2sb | до | +1.276 | -0.00188 | 8.67× |
| i2sb | после | +2.741 | -0.00972 | 8.65× |

## Обучение

По 1000 обновлений × effective batch 8 на одинаковых 21 391 train / 1 119 validation CLWD/OTR. Полный denoiser; lr 1e-5, seed 42. Checkpoint выбирался по masked MSE на фиксированных 64 validation-примерах при 4 шагах каждые 250 обновлений; тест не использовался для выбора.

| Модель | Параметры | Microbatch | Update time, мин | Wall time, мин | Выбранный update | Пик GPU, GB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| lbm | 2426231044 | 2 | 52.4 | 59.2 | 1000 | 56.6 |
| i2sb | 552807171 | 1 | 67.3 | 72.7 | 1000 | 38.4 |

LBM: BF16 autocast с FP32 параметрами, σ=0.005, вес pixel LPIPS 10. I²SB: FP32, EMA 0.99, OT-ODE, β_max=1, без clip_denoise. Одинаковое число показанных примеров не означает одинаковый объём вычислений.

## Валидационные кривые

| Этап | Метод | Шаги | Masked PSNR, дБ | LPIPS | p50, мс |
| --- | --- | ---: | ---: | ---: | ---: |
| до | i2sb | 1 | 19.928 | 0.03997 | 235.671 |
| до | i2sb | 2 | 19.865 | 0.03660 | 461.541 |
| до | i2sb | 4 | 19.302 | 0.03387 | 912.423 |
| до | i2sb | 8 | 18.625 | 0.03341 | 1815.802 |
| до | i2sb | 16 | 18.150 | 0.03411 | 3619.118 |
| до | i2sb | 32 | 17.876 | 0.03481 | 7236.007 |
| до | lbm | 1 | 10.775 | 0.08406 | 150.198 |
| до | lbm | 2 | 10.623 | 0.08507 | 220.170 |
| до | lbm | 4 | 10.535 | 0.08567 | 342.164 |
| до | lbm | 8 | 10.634 | 0.08468 | 608.320 |
| до | lbm | 16 | 10.691 | 0.08411 | 1112.764 |
| до | lbm | 32 | 10.734 | 0.08361 | 2175.979 |
| после | i2sb | 1 | 21.362 | 0.02978 | 235.574 |
| после | i2sb | 2 | 21.170 | 0.02628 | 461.266 |
| после | i2sb | 4 | 20.453 | 0.02461 | 912.802 |
| после | i2sb | 8 | 19.738 | 0.02436 | 1814.626 |
| после | i2sb | 16 | 19.249 | 0.02499 | 3619.953 |
| после | i2sb | 32 | 18.970 | 0.02562 | 7234.144 |
| после | lbm | 1 | 18.724 | 0.02534 | 148.996 |
| после | lbm | 2 | 17.890 | 0.02982 | 217.472 |
| после | lbm | 4 | 17.326 | 0.03351 | 345.821 |
| после | lbm | 8 | 17.233 | 0.03534 | 613.200 |
| после | lbm | 16 | 17.112 | 0.03730 | 1102.813 |
| после | lbm | 32 | 16.978 | 0.03882 | 2141.801 |

## Срезы теста

Все шаги и оба этапа; PITA не имеет чистого эталона и исключён из метрик качества.

| Прогон | Срез | N | Masked PSNR, дБ | LPIPS |
| --- | --- | ---: | ---: | ---: |
| pretrained/brushnet | otr/OTR_hard | 24 | 8.467 | 0.08951 |
| pretrained/brushnet | otr/OTR_easy | 24 | 12.032 | 0.08011 |
| pretrained/brushnet | clwd/test | 24 | 10.003 | 0.11779 |
| pretrained/brushnet | abo-ru/synthetic | 24 | 6.129 | 0.03316 |
| pretrained/i2sb-nfe1 | otr/OTR_hard | 24 | 21.786 | 0.01721 |
| pretrained/i2sb-nfe1 | otr/OTR_easy | 24 | 20.594 | 0.02553 |
| pretrained/i2sb-nfe1 | clwd/test | 24 | 19.026 | 0.05871 |
| pretrained/i2sb-nfe1 | abo-ru/synthetic | 24 | 22.139 | 0.00511 |
| pretrained/i2sb-nfe2 | otr/OTR_hard | 24 | 21.705 | 0.01462 |
| pretrained/i2sb-nfe2 | otr/OTR_easy | 24 | 20.583 | 0.02266 |
| pretrained/i2sb-nfe2 | clwd/test | 24 | 19.075 | 0.05884 |
| pretrained/i2sb-nfe2 | abo-ru/synthetic | 24 | 22.812 | 0.00132 |
| pretrained/i2sb-nfe4 | otr/OTR_hard | 24 | 21.003 | 0.01339 |
| pretrained/i2sb-nfe4 | otr/OTR_easy | 24 | 20.080 | 0.02075 |
| pretrained/i2sb-nfe4 | clwd/test | 24 | 18.783 | 0.05915 |
| pretrained/i2sb-nfe4 | abo-ru/synthetic | 24 | 22.380 | 0.00092 |
| pretrained/i2sb-nfe8 | otr/OTR_hard | 24 | 20.314 | 0.01299 |
| pretrained/i2sb-nfe8 | otr/OTR_easy | 24 | 19.516 | 0.02004 |
| pretrained/i2sb-nfe8 | clwd/test | 24 | 18.356 | 0.06072 |
| pretrained/i2sb-nfe8 | abo-ru/synthetic | 24 | 21.849 | 0.00092 |
| pretrained/i2sb-nfe16 | otr/OTR_hard | 24 | 19.846 | 0.01313 |
| pretrained/i2sb-nfe16 | otr/OTR_easy | 24 | 19.094 | 0.02035 |
| pretrained/i2sb-nfe16 | clwd/test | 24 | 18.015 | 0.06230 |
| pretrained/i2sb-nfe16 | abo-ru/synthetic | 24 | 21.490 | 0.00096 |
| pretrained/i2sb-nfe32 | otr/OTR_hard | 24 | 19.576 | 0.01337 |
| pretrained/i2sb-nfe32 | otr/OTR_easy | 24 | 18.838 | 0.02089 |
| pretrained/i2sb-nfe32 | clwd/test | 24 | 17.803 | 0.06340 |
| pretrained/i2sb-nfe32 | abo-ru/synthetic | 24 | 21.284 | 0.00099 |
| pretrained/input | otr/OTR_hard | 24 | 6.979 | 0.09613 |
| pretrained/input | otr/OTR_easy | 24 | 8.368 | 0.09773 |
| pretrained/input | clwd/test | 24 | 14.729 | 0.09204 |
| pretrained/input | abo-ru/synthetic | 24 | 10.839 | 0.01731 |
| pretrained/lama | otr/OTR_hard | 24 | 20.983 | 0.01117 |
| pretrained/lama | otr/OTR_easy | 24 | 18.891 | 0.02703 |
| pretrained/lama | clwd/test | 24 | 17.809 | 0.07438 |
| pretrained/lama | abo-ru/synthetic | 24 | 20.894 | 0.00151 |
| pretrained/lbm-nfe1 | otr/OTR_hard | 24 | 7.320 | 0.09503 |
| pretrained/lbm-nfe1 | otr/OTR_easy | 24 | 8.887 | 0.09446 |
| pretrained/lbm-nfe1 | clwd/test | 24 | 15.449 | 0.08457 |
| pretrained/lbm-nfe1 | abo-ru/synthetic | 24 | 11.074 | 0.01622 |
| pretrained/lbm-nfe2 | otr/OTR_hard | 24 | 7.203 | 0.09546 |
| pretrained/lbm-nfe2 | otr/OTR_easy | 24 | 8.784 | 0.09498 |
| pretrained/lbm-nfe2 | clwd/test | 24 | 15.365 | 0.08528 |
| pretrained/lbm-nfe2 | abo-ru/synthetic | 24 | 10.884 | 0.01649 |
| pretrained/lbm-nfe4 | otr/OTR_hard | 24 | 7.122 | 0.09593 |
| pretrained/lbm-nfe4 | otr/OTR_easy | 24 | 8.711 | 0.09560 |
| pretrained/lbm-nfe4 | clwd/test | 24 | 15.302 | 0.08586 |
| pretrained/lbm-nfe4 | abo-ru/synthetic | 24 | 10.710 | 0.01700 |
| pretrained/lbm-nfe8 | otr/OTR_hard | 24 | 7.174 | 0.09516 |
| pretrained/lbm-nfe8 | otr/OTR_easy | 24 | 8.818 | 0.09500 |
| pretrained/lbm-nfe8 | clwd/test | 24 | 15.438 | 0.08430 |
| pretrained/lbm-nfe8 | abo-ru/synthetic | 24 | 10.944 | 0.01626 |
| pretrained/lbm-nfe16 | otr/OTR_hard | 24 | 7.207 | 0.09472 |
| pretrained/lbm-nfe16 | otr/OTR_easy | 24 | 8.879 | 0.09467 |
| pretrained/lbm-nfe16 | clwd/test | 24 | 15.509 | 0.08330 |
| pretrained/lbm-nfe16 | abo-ru/synthetic | 24 | 11.092 | 0.01585 |
| pretrained/lbm-nfe32 | otr/OTR_hard | 24 | 7.239 | 0.09431 |
| pretrained/lbm-nfe32 | otr/OTR_easy | 24 | 8.932 | 0.09429 |
| pretrained/lbm-nfe32 | clwd/test | 24 | 15.553 | 0.08274 |
| pretrained/lbm-nfe32 | abo-ru/synthetic | 24 | 11.226 | 0.01552 |
| pretrained/sdxl-inpaint | otr/OTR_hard | 24 | 9.243 | 0.07911 |
| pretrained/sdxl-inpaint | otr/OTR_easy | 24 | 12.006 | 0.06557 |
| pretrained/sdxl-inpaint | clwd/test | 24 | 11.694 | 0.10519 |
| pretrained/sdxl-inpaint | abo-ru/synthetic | 24 | 8.956 | 0.02952 |
| pretrained/sdxl-turbo | otr/OTR_hard | 24 | 9.784 | 0.08706 |
| pretrained/sdxl-turbo | otr/OTR_easy | 24 | 11.009 | 0.08687 |
| pretrained/sdxl-turbo | clwd/test | 24 | 13.560 | 0.08802 |
| pretrained/sdxl-turbo | abo-ru/synthetic | 24 | 10.694 | 0.01620 |
| finetuned/i2sb-nfe1 | otr/OTR_hard | 24 | 21.556 | 0.01760 |
| finetuned/i2sb-nfe1 | otr/OTR_easy | 24 | 21.369 | 0.02454 |
| finetuned/i2sb-nfe1 | clwd/test | 24 | 23.717 | 0.03051 |
| finetuned/i2sb-nfe1 | abo-ru/synthetic | 24 | 22.429 | 0.00256 |
| finetuned/i2sb-nfe2 | otr/OTR_hard | 24 | 21.461 | 0.01500 |
| finetuned/i2sb-nfe2 | otr/OTR_easy | 24 | 21.281 | 0.02170 |
| finetuned/i2sb-nfe2 | clwd/test | 24 | 23.232 | 0.03067 |
| finetuned/i2sb-nfe2 | abo-ru/synthetic | 24 | 22.887 | 0.00114 |
| finetuned/i2sb-nfe4 | otr/OTR_hard | 24 | 20.801 | 0.01348 |
| finetuned/i2sb-nfe4 | otr/OTR_easy | 24 | 20.848 | 0.01954 |
| finetuned/i2sb-nfe4 | clwd/test | 24 | 22.380 | 0.03373 |
| finetuned/i2sb-nfe4 | abo-ru/synthetic | 24 | 22.592 | 0.00091 |
| finetuned/i2sb-nfe8 | otr/OTR_hard | 24 | 20.169 | 0.01282 |
| finetuned/i2sb-nfe8 | otr/OTR_easy | 24 | 20.339 | 0.01864 |
| finetuned/i2sb-nfe8 | clwd/test | 24 | 21.585 | 0.03646 |
| finetuned/i2sb-nfe8 | abo-ru/synthetic | 24 | 22.136 | 0.00089 |
| finetuned/i2sb-nfe16 | otr/OTR_hard | 24 | 19.751 | 0.01276 |
| finetuned/i2sb-nfe16 | otr/OTR_easy | 24 | 19.966 | 0.01867 |
| finetuned/i2sb-nfe16 | clwd/test | 24 | 21.075 | 0.03856 |
| finetuned/i2sb-nfe16 | abo-ru/synthetic | 24 | 21.808 | 0.00091 |
| finetuned/i2sb-nfe32 | otr/OTR_hard | 24 | 19.511 | 0.01287 |
| finetuned/i2sb-nfe32 | otr/OTR_easy | 24 | 19.739 | 0.01900 |
| finetuned/i2sb-nfe32 | clwd/test | 24 | 20.768 | 0.03988 |
| finetuned/i2sb-nfe32 | abo-ru/synthetic | 24 | 21.618 | 0.00093 |
| finetuned/lbm-nfe1 | otr/OTR_hard | 24 | 16.723 | 0.02816 |
| finetuned/lbm-nfe1 | otr/OTR_easy | 24 | 16.694 | 0.03071 |
| finetuned/lbm-nfe1 | clwd/test | 24 | 22.143 | 0.02701 |
| finetuned/lbm-nfe1 | abo-ru/synthetic | 24 | 18.827 | 0.00214 |
| finetuned/lbm-nfe2 | otr/OTR_hard | 24 | 15.547 | 0.03181 |
| finetuned/lbm-nfe2 | otr/OTR_easy | 24 | 15.537 | 0.03834 |
| finetuned/lbm-nfe2 | clwd/test | 24 | 21.114 | 0.03306 |
| finetuned/lbm-nfe2 | abo-ru/synthetic | 24 | 17.692 | 0.00303 |
| finetuned/lbm-nfe4 | otr/OTR_hard | 24 | 14.729 | 0.03625 |
| finetuned/lbm-nfe4 | otr/OTR_easy | 24 | 14.889 | 0.04440 |
| finetuned/lbm-nfe4 | clwd/test | 24 | 20.663 | 0.03557 |
| finetuned/lbm-nfe4 | abo-ru/synthetic | 24 | 16.984 | 0.00351 |
| finetuned/lbm-nfe8 | otr/OTR_hard | 24 | 14.639 | 0.03917 |
| finetuned/lbm-nfe8 | otr/OTR_easy | 24 | 14.808 | 0.04755 |
| finetuned/lbm-nfe8 | clwd/test | 24 | 20.529 | 0.03730 |
| finetuned/lbm-nfe8 | abo-ru/synthetic | 24 | 16.844 | 0.00398 |
| finetuned/lbm-nfe16 | otr/OTR_hard | 24 | 14.509 | 0.04113 |
| finetuned/lbm-nfe16 | otr/OTR_easy | 24 | 14.586 | 0.04986 |
| finetuned/lbm-nfe16 | clwd/test | 24 | 20.433 | 0.03870 |
| finetuned/lbm-nfe16 | abo-ru/synthetic | 24 | 16.797 | 0.00430 |
| finetuned/lbm-nfe32 | otr/OTR_hard | 24 | 14.423 | 0.04251 |
| finetuned/lbm-nfe32 | otr/OTR_easy | 24 | 14.461 | 0.05103 |
| finetuned/lbm-nfe32 | clwd/test | 24 | 20.326 | 0.03974 |
| finetuned/lbm-nfe32 | abo-ru/synthetic | 24 | 16.760 | 0.00450 |

## Выводы и ограничения

- На этом тесте I²SB после адаптации с одним шагом имеет наибольший masked PSNR, LaMa — наименьшую задержку. У I²SB четыре шага дают минимальный LPIPS. Жёсткого лимита задержки нет; эти точки отражают разные компромиссы.
- LBM улучшился относительно готовых весов, но masked PSNR остался ниже LaMa. Его исходные веса обучены на relighting: это перенос между задачами. I²SB начинает с inpaint-freeform1020, обученного при 256; оценка и адаптация здесь при 512. Результат не изолирует влияние архитектуры от инициализации.
- С ростом шагов masked PSNR после адаптации снижается. Метрики устанавливают этот факт, но не причину. Возможные причины — несовпадение задачи предобучения, краткий бюджет адаптации, баланс pixel/latent loss и поведение дискретного sampler. Эти объяснения требуют отдельных проверок.
- 108 исходных ID и порядок восстановлены из пилота. У ABO-RU небольшое отличие входных метрик от старого пилота (ΔPSNR около 0.0000043 дБ); исторические PNG-хеши отсутствуют. Все модели этого сравнения использовали одну восстановленную копию. Старый пилот хранится отдельно в `results/baselines.json`.
- Один seed, маленький тест и 1000 обновлений не устанавливают сходимость или универсальное преимущество метода. Для автомодерации отдельно потребуется оценить детектор масок; здесь маски известны.
- Замеры сохранены без изменения чисел. SHA256 обученных checkpoint записаны в `experiment.json`; публичной ссылки на эти веса нет. Точный повтор оценки требует исходных checkpoint из хранилища эксперимента. Обучение с нуля по указанному рецепту воспроизводит процедуру, но не гарантирует побитовое совпадение весов или задержек.
