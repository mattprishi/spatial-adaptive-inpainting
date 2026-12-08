"""Summarize measured before/after curves, costs and paired uncertainty; no automatic winner."""
import argparse,json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
from src.sota.compare import compare,load


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--models',nargs='+',choices=['lbm','i2sb','flux-fill'],default=['lbm','i2sb','flux-fill'])
    parser.add_argument('--runs-root',type=Path,default=ROOT/'runs/comparison')
    parser.add_argument('--training-root',type=Path,default=ROOT/'runs/short')
    parser.add_argument('--output',type=Path,default=ROOT/'results/comparison-v3')
    args=parser.parse_args(); models=args.models
    root=args.runs_root; out=args.output; out.mkdir(parents=True,exist_ok=True)
    all_metrics={}; deltas={}; rows=[]; val_rows=[]
    for stage in ['pretrained','finetuned']:
        for folder in sorted((root/stage).iterdir()):
            candidate=folder.name.removesuffix('-validation').split('-nfe')[0]
            if candidate in ['lbm','i2sb','flux-fill'] and candidate not in models: continue
            if not (folder/'COMPLETE').exists(): raise ValueError(f'Incomplete result: {folder}')
            metric=json.loads((folder/'metrics.json').read_text()); run=json.loads((folder/'run.json').read_text())
            key=stage+'/'+folder.name; all_metrics[key]=metric
            is_validation=folder.name.endswith('-validation')
            name=folder.name.removesuffix('-validation')
            method=name.split('-nfe')[0]; nfe=int(name.split('-nfe')[1]) if '-nfe' in name else run.get('model_config',{}).get('steps')
            m=metric['all']; timing=m.get('latency_ms') or {}
            row=dict(stage=stage,method=method,nfe=nfe,key=key,masked_psnr_db=m['masked_psnr_db'],
                     masked_mae=m['masked_mae'],lpips=m['lpips_alex'],ssim=m['ssim'],
                     p50_ms=timing.get('p50'),p95_ms=timing.get('p95'),count=m['count'],paired=m['paired'])
            (val_rows if is_validation else rows).append(row)
            if stage=='finetuned':
                before=root/'pretrained'/folder.name
                if (before/'COMPLETE').exists(): deltas[key]=compare(load(before),load(folder))
    rows.sort(key=lambda r:(r['stage']=='finetuned',r['method'],r['nfe'] or 0))
    val_rows.sort(key=lambda r:(r['stage']=='finetuned',r['method'],r['nfe'] or 0))
    costs={}
    for name in models:
        run=args.training_root/name
        events=[json.loads(line) for line in (run/'train.jsonl').read_text().splitlines()]
        cfg=json.loads((run/'config.json').read_text())
        completion=json.loads((run/'TRAINING_COMPLETE.json').read_text())
        validation=[json.loads(line) for line in (run/'validation.jsonl').read_text().splitlines()]
        best=min(validation,key=lambda r:r['masked_mse'])
        model_summary=json.loads((run/'model-summary.json').read_text()) if (run/'model-summary.json').exists() else {}
        costs[name]={'trainable_parameters':model_summary.get('trainable_parameters'),'wall_seconds_last_session':completion['seconds_this_session'],'selected_checkpoint_step':best['step'],'updates':events[-1]['step'],'effective_batch':cfg['batch_size'],
                     'sample_presentations':events[-1]['step']*cfg['batch_size'],
                     'train_update_seconds':sum(e['seconds'] for e in events),
                     'training_peak_allocated_gb':max(e['peak_allocated_gb'] for e in events),
                     'adaptation':'LoRA rank 16' if name=='flux-fill' else 'full denoiser',
                     'learning_rate':cfg['lr']}
    frontier=[]
    candidates=[r for r in val_rows if r['stage']=='finetuned' and r['p50_ms'] is not None]
    for row in candidates:
        dominates=lambda other: (other['p50_ms']<=row['p50_ms'] and other['masked_psnr_db']>=row['masked_psnr_db'] and
                                (other['p50_ms']<row['p50_ms'] or other['masked_psnr_db']>row['masked_psnr_db']))
        if not any(dominates(other) for other in candidates): frontier.append(row)
    payload={'models':models,'deferred_models':[m for m in ['lbm','i2sb','flux-fill'] if m not in models],'test_rows':rows,'validation_rows':val_rows,'paired_changes':deltas,'metrics_by_dataset':all_metrics,
             'training_costs':costs,'validation_psnr_latency_frontier':frontier,
             'selection':'No single winner without a latency limit; inspect validation frontier and LPIPS',
             'limitations':['108-image reconstructed pilot: 96 paired examples, 12 PITA without clean targets',
                'ABO-RU reconstruction has small differences from historical input metrics; all current methods use the identical new copy',
                'LBM published initialization is relighting, not a released watermark/inpainting checkpoint',
                'I2SB ready inpainting checkpoint uses OT-ODE and was pretrained at 256; all current inference/fine-tuning is at 512',
                ('FLUX uses LoRA, other SOTA use full-denoiser tuning; equal sample exposure is not equal parameter/compute budget' if 'flux-fill' in models else 'FLUX is deferred and not included in this before/after comparison'),
                'One training seed; bootstrap CIs cover test-image sampling only','Only 1000 updates; convergence and generalization are not established',
                'Spatial ablations are deferred; this comparison does not establish their benefit']}
    (out/'results.json').write_text(json.dumps(payload,indent=2)+'\n')
    lines=['# Ready SOTA models before and after short adaptation','',
           'Common test: 108 original source IDs; 512 long side; fixed inference seed 42; one first-image warmup. Metrics use 96 paired images; timings include PITA.',
           '','| Stage | Model | Steps | Masked PSNR dB | LPIPS | p50 ms | p95 ms |',
           '| --- | --- | ---: | ---: | ---: | ---: | ---: |']
    def fmt(x): return '—' if x is None else f'{x:.3f}'
    for row in rows:
        lines.append('| '+' | '.join([row['stage'],row['method'],str(row['nfe'] or '—'),fmt(row['masked_psnr_db']),('—' if row['lpips'] is None else f'{row["lpips"]:.5f}'),fmt(row['p50_ms']),fmt(row['p95_ms'])])+' |')
    lines+=['','![Quality versus latency](quality_latency.svg)','','## Changes after adaptation','']
    for name in models:
        point=deltas[f'finetuned/{name}-nfe4']; lo,hi=point['bootstrap_95ci_db']
        lines.append(f'- {name}, 4 steps: Δ masked PSNR {point["delta_masked_psnr_db"]:+.3f} dB; paired clean-image bootstrap 95% CI [{lo:+.3f}, {hi:+.3f}].')
    lines+=['','## Training cost','', '| Model | Adaptation | Trainable parameters | Updates × batch | Update time, min | Last session wall time, min | Selected update | Peak GPU GB |', '| --- | --- | ---: | --- | ---: | ---: | ---: | ---: |']
    for name,c in costs.items():
        lines.append(f'| {name} | {c["adaptation"]} | {c["trainable_parameters"] or '—'} | {c["updates"]} × {c["effective_batch"]} | {c["train_update_seconds"]/60:.1f} | {c["wall_seconds_last_session"]/60:.1f} | {c["selected_checkpoint_step"]} | {c["training_peak_allocated_gb"]:.1f} |')
    lines+=['','## Interpretation','',
        'A positive paired change means higher masked PSNR after the fixed adaptation budget; it does not prove convergence or a general SOTA ranking.',
        'There is no hard latency limit. The non-dominated validation points in masked PSNR / p50 latency are:']
    lines+=['- '+r['method']+f', {r["nfe"]} steps: {r["masked_psnr_db"]:.3f} dB, {r["p50_ms"]:.1f} ms.' for r in frontier]
    lines+=['','LPIPS can favor a different point. Check per-dataset metrics before selecting the architecture for spatial ablations.',
            '','## Artifact notes','',
            'Each evaluation contains metrics.json, run.json, per_image.jsonl and a COMPLETE marker. Training folders contain configurations, per-update logs, validation logs and completion records.',
            'Snapshot paths are project-relative; recorded manifest/code SHA256 values describe original server files. No images, datasets, model weights or credentials are included.',
            '','## Limitations','']+['- '+s for s in payload['limitations']]
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(12,4),layout='constrained')
    colors={'lbm':'tab:blue','i2sb':'tab:orange','flux-fill':'tab:green'}
    for stage,style in [('pretrained','--'),('finetuned','-')]:
        for name,color in colors.items():
            if name not in models: continue
            points=sorted([r for r in rows if r['stage']==stage and r['method']==name],key=lambda r:r['p50_ms'])
            for ax,key in zip(axes,['masked_psnr_db','lpips']):
                ax.plot([r['p50_ms'] for r in points],[r[key] for r in points],style,marker='o',color=color,label=f'{name}: {stage}')
    for ax,key in zip(axes,['Masked PSNR (dB), higher is better','LPIPS, lower is better']):
        for name in ['lama','sdxl-inpaint','sdxl-turbo','brushnet']:
            r=next(r for r in rows if r['method']==name)
            ax.scatter(r['p50_ms'],r['masked_psnr_db'] if ax is axes[0] else r['lpips'],marker='x',color='black')
            ax.annotate(name,(r['p50_ms'],r['masked_psnr_db'] if ax is axes[0] else r['lpips']),fontsize=7)
        ax.set_xscale('log'); ax.set_xlabel('p50 latency, ms (log scale)'); ax.set_ylabel(key); ax.grid(alpha=.2)
    axes[0].legend(fontsize=7)
    fig.savefig(out/'quality_latency.png',dpi=180); fig.savefig(out/'quality_latency.svg')
    print('COMPARISON_REPORT_COMPLETE')

if __name__=='__main__': main()
