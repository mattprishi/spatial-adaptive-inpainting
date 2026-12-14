"""Rebuild the sole report from raw measurements; no GPU or checkpoints needed."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

from .artifacts import ROOT, verify_split
from .compare import compare
from .metrics import summarize

DEFAULT = ROOT/'results/sota/sota_comparison'


def read_experiment(folder):
    metadata = json.loads((folder/'experiment.json').read_text())
    groups = defaultdict(list)
    for line in (folder/'measurements.jsonl').read_text().splitlines():
        row = json.loads(line)
        name = row.pop('run')
        groups[name].append(row)
    if set(groups) != set(metadata['runs']):
        raise ValueError('Run metadata and measurements differ')
    for name, rows in groups.items():
        if len({r['id'] for r in rows}) != len(rows):
            raise ValueError(f'Duplicate sample IDs in {name}')
        if any(r['outside_input_mae'] != 0 for r in rows):
            raise ValueError(f'Changed pixels outside mask: {name}')
        if name.endswith('-validation'):
            expected = metadata['training']['lbm']['validation_ids']
            if [r['id'] for r in rows] != expected:
                raise ValueError(f'Validation subset changed: {name}')
        else:
            verify_split(rows, 'test')
    return metadata, groups


def aggregate(groups):
    result = {}
    for name, rows in groups.items():
        datasets = defaultdict(list)
        for row in rows:
            datasets[f"{row['dataset']}/{row['official_split']}"] .append(row)
        result[name] = {'all': summarize(rows), 'by_dataset': {k:summarize(v) for k,v in datasets.items()}}
    return result


def row_order(name):
    stage, label = name.split('/')
    method, _, steps = label.removesuffix('-validation').partition('-nfe')
    return stage == 'finetuned', method, int(steps or 0)


def render(folder, output):
    metadata, groups = read_experiment(folder)
    metrics = aggregate(groups)
    output.mkdir(parents=True, exist_ok=True)
    lines = ['# I²SB и LBM: готовые веса и короткое дообучение', '',
             'Эксперимент 7 декабря 2026 года. Источник чисел — `measurements.jsonl`; настройки, происхождение весов и стоимость обучения — `experiment.json`. Этот файл и графики генерируются командой из [инструкции](../../../output/sota/README.md).', '',
             '## Протокол', '',
             'Общий тест: 108 изображений в фиксированном порядке; качество на 96 парных примерах, задержка на 108 с учётом PITA. Длинная сторона 512, batch 1, seed 42 перед каждым изображением, один прогрев на первом изображении. A100-SXM4-80GB; измерения задержки выполнялись последовательно и не пересекались с обучением.', '',
             'Masked PSNR = −10 log10(mean(masked MSE)): сначала средняя квадратичная ошибка внутри маски для каждого изображения, затем среднее по изображениям. Выше — лучше. LPIPS AlexNet считается на полном исходном кадре; ниже — лучше. p50/p95 — медиана и 95-й процентиль задержки одного изображения. Таймер включает подготовку PIL, инференс, масштабирование и вклейку; исключает загрузку весов, файловый ввод/вывод и вычисление метрик.', '',
             '## Тестовые результаты', '',
             '| Этап | Метод | Шаги | Masked PSNR, дБ ↑ | LPIPS ↓ | p50, мс | p95, мс |',
             '| --- | --- | ---: | ---: | ---: | ---: | ---: |']
    def fmt(x, digits=3):
        return '—' if x is None else f'{x:.{digits}f}'
    for name in sorted(groups, key=row_order):
        if name.endswith('-validation'):
            continue
        stage, method, steps = row_order(name)
        run = metadata['runs'][name]
        config = metadata.get('model_configs', {}).get(run.get('model_config_ref'), {})
        steps = steps or config.get('steps') or '—'
        m = metrics[name]['all']; latency = m.get('latency_ms', {})
        lines.append(f"| {'после' if stage else 'до'} | {method} | {steps} | {fmt(m['masked_psnr_db'])} | {fmt(m['lpips_alex'],5)} | {fmt(latency.get('p50'))} | {fmt(latency.get('p95'))} |")
    lines += ['', '![Качество и задержка](quality_latency.svg)', '', '![Качество и число шагов](quality_steps.svg)', '', '## Изменение качества после обучения', '',
              'Парный bootstrap, 2000 повторов, seed 42; повторные оверлеи одного чистого изображения объединены по его хешу. Интервалы отражают выборку тестовых изображений, не вариативность обучения.', '',
              '| Модель | Шаги | Δ masked PSNR, дБ | 95% интервал |', '| --- | ---: | ---: | --- |']
    for model in metadata['protocol']['models']:
        for steps in metadata['protocol']['steps']:
            def paired(stage):
                return {r['id']:r for r in groups[f'{stage}/{model}-nfe{steps}'] if r.get('masked_mse') is not None}
            delta = compare(paired('pretrained'), paired('finetuned'))
            lo, hi = delta['bootstrap_95ci_db']
            lines.append(f"| {model} | {steps} | {delta['delta_masked_psnr_db']:+.3f} | [{lo:+.3f}, {hi:+.3f}] |")
    lines += ['', '## Сопоставление с LaMa', '',
              'LaMa — сильнейший бейзлайн по masked PSNR в этом повторном замере. Ниже один шаг у обеих bridge-моделей, до и после обучения. Δ — относительно LaMa; отношение p50 больше 1 означает более медленный инференс.', '',
              '| Модель | Этап | Δ PSNR к LaMa, дБ | Δ LPIPS к LaMa | p50 / LaMa |', '| --- | --- | ---: | ---: | ---: |']
    baseline = metrics['pretrained/lama']['all']
    for model in metadata['protocol']['models']:
        for stage in ['pretrained', 'finetuned']:
            point = metrics[f'{stage}/{model}-nfe1']['all']
            lines.append(f"| {model} | {'до' if stage=='pretrained' else 'после'} | {point['masked_psnr_db']-baseline['masked_psnr_db']:+.3f} | {point['lpips_alex']-baseline['lpips_alex']:+.5f} | {point['latency_ms']['p50']/baseline['latency_ms']['p50']:.2f}× |")
    lines += ['', '## Обучение', '',
              'По 1000 обновлений × effective batch 8 на одинаковых 21 391 train / 1 119 validation CLWD/OTR. Полный denoiser; lr 1e-5, seed 42. Checkpoint выбирался по masked MSE на фиксированных 64 validation-примерах при 4 шагах каждые 250 обновлений; тест не использовался для выбора.', '',
              '| Модель | Параметры | Microbatch | Update time, мин | Wall time, мин | Выбранный update | Пик GPU, GB |', '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for model, train in metadata['training'].items():
        best = min(train['validation'], key=lambda row:row['masked_mse'])
        lines.append(f"| {model} | {train['trainable_parameters']} | {train['config']['microbatch']} | {train['update_seconds']/60:.1f} | {train['completion']['seconds_this_session']/60:.1f} | {best['step']} | {train['peak_allocated_gb']:.1f} |")
    lines += ['', 'LBM: BF16 autocast с FP32 параметрами, σ=0.005, вес pixel LPIPS 10. I²SB: FP32, EMA 0.99, OT-ODE, β_max=1, без clip_denoise. Одинаковое число показанных примеров не означает одинаковый объём вычислений.', '',
              '## Валидационные кривые', '',
              '| Этап | Метод | Шаги | Masked PSNR, дБ | LPIPS | p50, мс |', '| --- | --- | ---: | ---: | ---: | ---: |']
    for name in sorted(groups, key=row_order):
        if not name.endswith('-validation'): continue
        stage, method, steps = row_order(name); m = metrics[name]['all']
        lines.append(f"| {'после' if stage else 'до'} | {method} | {steps} | {fmt(m['masked_psnr_db'])} | {fmt(m['lpips_alex'],5)} | {fmt(m.get('latency_ms',{}).get('p50'))} |")
    lines += ['', '## Срезы теста', '',
              'Все шаги и оба этапа; PITA не имеет чистого эталона и исключён из метрик качества.', '',
              '| Прогон | Срез | N | Masked PSNR, дБ | LPIPS |', '| --- | --- | ---: | ---: | ---: |']
    for name in sorted(groups, key=row_order):
        if name.endswith('-validation'): continue
        for label, m in metrics[name]['by_dataset'].items():
            if not m['paired']: continue
            lines.append(f"| {name} | {label} | {m['paired']} | {fmt(m['masked_psnr_db'])} | {fmt(m['lpips_alex'],5)} |")
    lines += ['', '## Выводы и ограничения', '',
              '- На этом тесте I²SB после адаптации с одним шагом имеет наибольший masked PSNR, LaMa — наименьшую задержку. У I²SB четыре шага дают минимальный LPIPS. Жёсткого лимита задержки нет; эти точки отражают разные компромиссы.',
              '- LBM улучшился относительно готовых весов, но masked PSNR остался ниже LaMa. Его исходные веса обучены на relighting: это перенос между задачами. I²SB начинает с inpaint-freeform1020, обученного при 256; оценка и адаптация здесь при 512. Результат не изолирует влияние архитектуры от инициализации.',
              '- С ростом шагов masked PSNR после адаптации снижается. Метрики устанавливают этот факт, но не причину. Возможные причины — несовпадение задачи предобучения, краткий бюджет адаптации, баланс pixel/latent loss и поведение дискретного sampler. Эти объяснения требуют отдельных проверок.',
              '- 108 исходных ID и порядок восстановлены из пилота. У ABO-RU небольшое отличие входных метрик от старого пилота (ΔPSNR около 0.0000043 дБ); исторические PNG-хеши отсутствуют. Все модели этого сравнения использовали одну восстановленную копию. Старый пилот хранится отдельно в `results/baselines.json`.',
              '- Один seed, маленький тест и 1000 обновлений не устанавливают сходимость или универсальное преимущество метода. Для автомодерации отдельно потребуется оценить детектор масок; здесь маски известны.',
              '- Замеры сохранены без изменения чисел. SHA256 обученных checkpoint записаны в `experiment.json`; публичной ссылки на эти веса нет. Точный повтор оценки требует исходных checkpoint из хранилища эксперимента. Обучение с нуля по указанному рецепту воспроизводит процедуру, но не гарантирует побитовое совпадение весов или задержек.', '']
    (output/'REPORT.md').write_text('\n'.join(lines))
    plot(metrics, output)
    return metrics


def plot(metrics, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['svg.hashsalt'] = 'bridge-comparison'
    fig, axes = plt.subplots(1,2,figsize=(12,4),layout='constrained')
    for stage, style in [('pretrained','--'),('finetuned','-')]:
        for model, color in [('lbm','tab:blue'),('i2sb','tab:orange')]:
            points = [metrics[f'{stage}/{model}-nfe{steps}']['all'] for steps in [1,2,4,8,16,32]]
            for ax, key in zip(axes,['masked_psnr_db','lpips_alex']):
                ax.plot([p['latency_ms']['p50'] for p in points],[p[key] for p in points],style,marker='o',color=color,label=f'{model}: {stage}')
    for ax, key, label in zip(axes,['masked_psnr_db','lpips_alex'],['Masked PSNR (dB), higher is better','LPIPS, lower is better']):
        for model in ['lama','sdxl-inpaint','sdxl-turbo','brushnet']:
            m = metrics[f'pretrained/{model}']['all']
            ax.scatter(m['latency_ms']['p50'],m[key],marker='x',color='black')
            ax.annotate(model,(m['latency_ms']['p50'],m[key]),fontsize=7)
        ax.set_xscale('log'); ax.set_xlabel('p50 latency, ms (log scale)'); ax.set_ylabel(label); ax.grid(alpha=.2)
    axes[0].legend(fontsize=7)
    fig.savefig(output/'quality_latency.svg',metadata={'Date':None})
    plt.close(fig)
    fig, axes = plt.subplots(1,2,figsize=(12,4),layout='constrained')
    steps = [1,2,4,8,16,32]
    for stage, style in [('pretrained','--'),('finetuned','-')]:
        for model, color in [('lbm','tab:blue'),('i2sb','tab:orange')]:
            for ax, key in zip(axes,['masked_psnr_db','lpips_alex']):
                ax.plot(steps,[metrics[f'{stage}/{model}-nfe{n}']['all'][key] for n in steps],
                        style,marker='o',color=color,label=f'{model}: {stage}')
    for ax, key, label in zip(axes,['masked_psnr_db','lpips_alex'],['Masked PSNR (dB), higher is better','LPIPS, lower is better']):
        ax.axhline(metrics['pretrained/lama']['all'][key],color='black',linestyle=':',label='LaMa')
        ax.set_xscale('log',base=2); ax.set_xticks(steps,labels=steps)
        ax.set_xlabel('Inference steps (NFE)'); ax.set_ylabel(label); ax.grid(alpha=.2)
    axes[0].legend(fontsize=7)
    fig.savefig(output/'quality_steps.svg',metadata={'Date':None})
    plt.close(fig)



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=DEFAULT)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--metrics-json', type=Path, help='Optional derived full-precision aggregates; not versioned')
    args = parser.parse_args()
    metrics = render(args.input, args.output or args.input)
    if args.metrics_json:
        args.metrics_json.write_text(json.dumps(metrics,indent=2)+'\n')
    print(f'Rebuilt {len(metrics)} evaluations')


if __name__ == '__main__':
    main()
