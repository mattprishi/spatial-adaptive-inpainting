"""Original-grid paired evaluation and synchronized batch-one latency.

Run final latency measurements when both GPUs are free of training jobs.
Each distinct padded model shape is warmed up independently.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
from PIL import Image
import torch

from src.baselines.run import restore, read_sample, load_lama, load_diffusion, STEPS, GUIDANCE, STRENGTH, SDXL_MODELS, BRUSHNET_BASE
from src.eval import image_metrics, load_lpips
from .models import build_model
from .train import weights_module, validation_indices

def tensor(image,device):
    return torch.from_numpy(np.array(image)).permute(2,0,1)[None].to(device).float()/127.5-1

def summarize(rows):
    paired=[r for r in rows if 'mse' in r]
    result={'count':len(rows),'paired':len(paired)}
    for key in ['mse','masked_mse','masked_mae','ssim','lpips_alex','outside_input_mae']:
        values=[r[key] for r in rows if r.get(key) is not None]
        result[key]=float(np.mean(values)) if values else None
    for prefix in ['','masked_']:
        value=result[prefix+'mse']
        result[prefix+'psnr_db']=None if value is None else -10*math.log10(max(value,1e-12))
    times=[r['seconds']*1000 for r in rows if r.get('seconds') is not None]
    if times: result['latency_ms']={'p50':float(np.percentile(times,50)),'p95':float(np.percentile(times,95)),'mean':float(np.mean(times))}
    return result

@torch.inference_mode()
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--method',choices=['sota','input','lama','sdxl-inpaint','sdxl-turbo','brushnet','flux-fill'],required=True)
    p.add_argument('--checkpoint',type=Path)
    p.add_argument('--baseline-assets',type=Path)
    p.add_argument('--flux-model',default='weights/flux-fill')
    p.add_argument('--flux-lora',type=Path)
    p.add_argument('--steps',type=int,default=4)
    p.add_argument('--size',type=int)
    p.add_argument('--limit',type=int)
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--warmup',type=int,default=5)
    p.add_argument('--seed',type=int,default=20261207)
    p.add_argument('--seed-mode',choices=['per-image','fixed'],default='per-image')
    p.add_argument('--warmup-mode',choices=['per-shape','first-image'],default='per-shape')
    p.add_argument('--skip-lpips',action='store_true')
    p.add_argument('--no-png',action='store_true')
    p.add_argument('--save-examples',type=int,default=0)
    p.add_argument('--quality-only',action='store_true',help='Do not report contended validation timings')
    a=p.parse_args()
    if a.output.exists(): raise ValueError('Use a new output directory')
    a.output.mkdir(parents=True)
    rows=[json.loads(line) for line in a.manifest.read_text().splitlines() if line.strip()]
    if a.limit: rows=rows[:a.limit]
    device=torch.device(a.device)
    torch.cuda.set_device(device); torch.set_num_threads(4)
    model=None; config={}; size=a.size or 512
    if a.method=='sota':
        if not a.checkpoint: p.error('--checkpoint is required')
        state=torch.load(a.checkpoint,map_location='cpu',weights_only=False)
        config=state['config']; size=a.size or config['size']
        model=build_model(config,pretrained=False)
        weights_module(model,config['method']).load_state_dict(state['weights'])
        del state
        model.to(device).eval()
        def predict(image,mask):
            x=tensor(image,device)
            m=torch.from_numpy(np.array(mask))[None,None].to(device).float()/255
            batch={'input':x,'mask':m,'valid':torch.ones_like(m)}
            with torch.autocast('cuda',dtype=torch.bfloat16,enabled=config.get('amp',True)):
                result=model.sample(batch,a.steps)
            rgb=((result[0].float().clamp(-1,1)+1)*127.5).round().byte().permute(1,2,0).cpu().numpy()
            return Image.fromarray(rgb)
    elif a.method=='flux-fill':
        from .flux import load_flux_predictor
        predict,config=load_flux_predictor(a.flux_model,a.flux_lora,a.steps,device)
    elif a.method=='lama':
        assets=json.loads(a.baseline_assets.read_text()) if a.baseline_assets else {}
        predict=load_lama(assets.get('lama',{}).get('path'),device)
    elif a.method=='input': predict=None
    else:
        config={'steps':STEPS[a.method],'strength':STRENGTH.get(a.method),'guidance':GUIDANCE[a.method],
                'checkpoint':SDXL_MODELS.get(a.method),'base_model':BRUSHNET_BASE}
        options=SimpleNamespace(model=a.method,checkpoint=None,offload=False,
                                prompt='natural photo, clean background',seed=a.seed)
        if a.baseline_assets:
            assets=json.loads(a.baseline_assets.read_text())
            config['asset_provenance']=assets[a.method]
            if a.method=='brushnet':
                options.checkpoint=assets[a.method]['path']
                config['base_model']=assets[a.method]['base_path']
            else: config['checkpoint']=assets[a.method]['path']
        predict=load_diffusion(options,config,device)
    metric=load_lpips(device) if not a.skip_lpips else None
    metadata={**vars(a),'model_config':config,'size':size,'gpu':torch.cuda.get_device_name(device),
              'torch':torch.__version__,'manifest_sha256':hashlib.sha256(a.manifest.read_bytes()).hexdigest(),
              'latency_protocol':f'{a.warmup} warmups, mode={a.warmup_mode}; PIL + inference + resize + composite; no file IO or metrics'}
    (a.output/'run.json').write_text(json.dumps(metadata,default=str,indent=2)+'\n')
    warmed=set(); results=[]
    examples=set(validation_indices(rows,a.save_examples,10007))
    with (a.output/'per_image.jsonl').open('w') as log:
        for i,row in enumerate(rows):
            source,mask=read_sample(a.manifest.parent,row)
            scale=size/max(source.size)
            padded=tuple(math.ceil(max(1,round(v*scale))/64)*64 for v in source.size)
            needs_warmup=(padded not in warmed) if a.warmup_mode=='per-shape' else i==0
            if predict and not a.quality_only and needs_warmup:
                for _ in range(a.warmup): restore(predict,source,mask,size)
                warmed.add(padded)
            seed=a.seed if a.seed_mode=='fixed' else a.seed+int(hashlib.sha256(row['id'].encode()).hexdigest()[:8],16)%1000000
            torch.manual_seed(seed); np.random.seed(seed)
            if a.method in STEPS: options.seed=seed
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
            tick=perf_counter()
            prediction=restore(predict,source,mask,size) if predict else source
            torch.cuda.synchronize(device)
            seconds=perf_counter()-tick
            pred=np.asarray(prediction,dtype=np.float32)/255
            original=np.asarray(source,dtype=np.float32)/255
            area=np.asarray(mask)>=128
            outside=np.abs(pred-original)[~area]
            record={'id':row['id'],'dataset':row['dataset'],'official_split':row.get('official_split',row.get('split')),
                    'target_sha256':row.get('target_sha256'),
                    'seconds':seconds if predict and not a.quality_only else None,'mask_fraction':float(area.mean()),
                    'outside_input_mae':float(outside.mean()) if outside.size else 0.,
                    'peak_allocated_gb':torch.cuda.max_memory_allocated(device)/1e9}
            assert record['outside_input_mae']==0, 'Compositing changed pixels outside mask'
            if row.get('target'):
                with Image.open(a.manifest.parent/row['target']) as f: target=np.asarray(f.convert('RGB'),dtype=np.float32)/255
                record.update({k:float(v) if v is not None else None for k,v in image_metrics(pred,target,area,metric).items()})
                gy,gx=np.gradient(target.mean(axis=2))
                record['clean_texture_gradient']=float(np.hypot(gx,gy)[area].mean()) if area.any() else None
            if row.get('alpha'):
                with Image.open(a.manifest.parent/row['alpha']) as f: alpha=np.asarray(f.convert('L'),dtype=np.float32)/255
                record['mean_alpha_in_mask']=float(alpha[area].mean())
            results.append(record); log.write(json.dumps(record)+'\n'); log.flush()
            if not a.no_png or i in examples: prediction.save(a.output/f'{row["id"]}.png')
            if (i+1)%25==0: print('evaluated',i+1,'/',len(rows),flush=True)
    grouped={}
    for row in results:
        label=f'{row["dataset"]}/{row["official_split"]}'
        grouped.setdefault(label,[]).append(row)
    (a.output/'metrics.json').write_text(json.dumps({'all':summarize(results),'by_dataset':{k:summarize(v) for k,v in grouped.items()}},indent=2)+'\n')
    (a.output/'COMPLETE').write_text(str(len(results)))

if __name__=='__main__': main()
