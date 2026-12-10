"""Bounded full-network training with deterministic batches and atomic checkpoints."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch.utils.data._utils.collate import default_collate
from torch_ema import ExponentialMovingAverage

from .selection import validation_indices
from .artifacts import file_sha256, verify_split
from .dataset import Pairs
from .models import build_model

def weights_module(model,method):
    return model.net if method=='i2sb' else model.model.denoiser

def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

def to_device(batch,device):
    return {k:v.to(device) if isinstance(v,torch.Tensor) else v for k,v in batch.items()}

def save_atomic(data,path):
    temporary=path.with_suffix('.partial')
    torch.save(data,temporary)
    temporary.replace(path)

def evaluate(model,dataset,device,steps,limit=32,seed=10007,amp=True):
    model.eval()
    errors=[]
    with torch.no_grad(),torch.random.fork_rng(devices=[device.index or 0]):
        selected=validation_indices(dataset.rows,limit,seed)
        for i in selected:
            torch.manual_seed(seed+i)
            batch=to_device(default_collate([dataset[i]]),device)
            with torch.autocast('cuda',dtype=torch.bfloat16,enabled=amp):
                prediction=model.sample(batch,steps).float().clamp(-1,1)
            # Compare actual quantized, composited pixel predictions in [0,1].
            prediction=((prediction+1)*127.5).round()/255
            target=(batch['target']+1)/2
            mask=batch['mask'].bool().expand_as(prediction)
            if mask.any(): errors.append((prediction-target).square()[mask].mean().item())
    model.train()
    mse=float(np.mean(errors))
    return {'masked_mse':mse,'masked_psnr_db':-10*math.log10(max(mse,1e-12)),'n':len(errors),'steps':steps,
            'sample_ids':[dataset.rows[i]['id'] for i in selected]}

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--config',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--steps',type=int)
    p.add_argument('--resume',action='store_true')
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--profile-only',action='store_true',help='Measure training memory/time without checkpoint or validation')
    args=p.parse_args()
    cfg=json.loads(args.config.read_text())
    if args.steps is not None: cfg['updates']=args.steps
    output=args.output
    output.mkdir(parents=True,exist_ok=True)
    latest=output/'latest.pt'
    if (output/'config.json').exists() and not args.resume:
        raise ValueError('Run already exists; use --resume or a new output directory')
    if args.resume and not latest.exists(): raise ValueError('No checkpoint to resume')
    device=torch.device(args.device)
    torch.cuda.set_device(device)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=True
    seed_all(cfg['seed'])
    train=Pairs(cfg['train_manifest'],cfg['size'])
    val=Pairs(cfg['val_manifest'],cfg['size'])
    verify_split(train.rows,'train')
    verify_split(val.rows,'val')
    cfg['initialization_sha256']=file_sha256(Path(cfg['initialization_checkpoint']))
    th={r['target_sha256'] for r in train.rows}; vh={r['target_sha256'] for r in val.rows}
    assert not th&vh, 'Clean image leakage across train and validation'
    for key in ['train_manifest','val_manifest']:
        cfg[key+'_sha256']=hashlib.sha256(Path(cfg[key]).read_bytes()).hexdigest()
    code_root=Path(__file__).resolve().parents[2]
    cfg['code_sha256']={name:hashlib.sha256((code_root/name).read_bytes()).hexdigest()
                        for name in sorted(str(p.relative_to(code_root)) for p in (code_root/'src/bridges').glob('*.py'))}
    cfg['upstream_commits']={'LBM':'cafebc46a9ac16dcc61691d289cc4676b5c75380',
                             'I2SB':'1ffdfaaf05495ef883ece2c1fe991b3049f814cc'}
    if args.resume:
        old=json.loads((output/'config.json').read_text())
        assert all(old[k]==cfg[k] for k in cfg if k!='updates'), 'Configuration changed on resume'
    completion=output/'TRAINING_COMPLETE.json'
    if args.resume and completion.exists():
        done=json.loads(completion.read_text())
        if done['updates']==cfg['updates'] and (output/'best.pt').exists():
            print('Reusing completed training with verified config/code/data:',output)
            return
    (output/'config.json').write_text(json.dumps(cfg,indent=2)+'\n')
    model=build_model(cfg).to(device).train()
    params=list(model.trainable())
    (output/'model-summary.json').write_text(json.dumps({'trainable_parameters':sum(p.numel() for p in params)},indent=2)+'\n')
    optimizer=torch.optim.AdamW(params,lr=cfg['lr'],weight_decay=0.,fused=True)
    ema=ExponentialMovingAverage(params,decay=cfg['ema']) if cfg.get('ema') else None
    step0=0; best=float('inf')
    if args.resume:
        state=torch.load(latest,map_location='cpu',weights_only=False)
        weights_module(model,cfg['method']).load_state_dict(state['weights'])
        optimizer.load_state_dict(state['optimizer'])
        if ema: ema.load_state_dict(state['ema']); ema.to(device)
        step0=state['step']; best=state['best']
        del state
        # Drop log entries after the last atomic checkpoint before replaying updates.
        for name in ['train.jsonl','validation.jsonl']:
            path=output/name
            if path.exists():
                records=[json.loads(line) for line in path.read_text().splitlines()]
                path.write_text(''.join(json.dumps(row)+'\n' for row in records if row['step']<=step0))
    print(json.dumps({'event':'MODEL_READY','pid':os.getpid(),'params':sum(p.numel() for p in params),
                      'device':torch.cuda.get_device_name(device),'train':len(train),'val':len(val)}),flush=True)
    start=time.monotonic()
    with (output/'train.jsonl').open('a') as log:
        for step in range(step0,cfg['updates']):
            tick=time.monotonic()
            # Independent per-update RNG makes resume and matched ablations reproducible.
            seed_all(cfg['seed']*1000003+step)
            indices=np.random.default_rng(cfg['seed']*1000003+step).integers(0,len(train),size=cfg['batch_size'])
            optimizer.zero_grad(set_to_none=True)
            total=0.; components={}
            for offset in range(0,cfg['batch_size'],cfg['microbatch']):
                batch=to_device(default_collate([train[int(i)] for i in indices[offset:offset+cfg['microbatch']]]),device)
                weight=len(batch['input'])/cfg['batch_size']
                with torch.autocast('cuda',dtype=torch.bfloat16,enabled=cfg.get('amp',True)):
                    result=model(batch)
                    loss=result['loss']*weight
                if not torch.isfinite(loss): raise FloatingPointError(f'Nonfinite loss at update {step}')
                loss.backward()
                total+=loss.item()
                for k,v in result.items():
                    if v.numel()==1: components[k]=components.get(k,0)+v.detach().item()*weight
            norm=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
            optimizer.step()
            if ema: ema.update()
            torch.cuda.synchronize(device)
            event={'step':step+1,'loss':total,'grad_norm':float(norm),'seconds':time.monotonic()-tick,
                   'peak_allocated_gb':torch.cuda.max_memory_allocated(device)/1e9,'components':components}
            log.write(json.dumps(event)+'\n'); log.flush()
            if step<5 or (step+1)%10==0: print(json.dumps(event),flush=True)
            last=step+1==cfg['updates']
            if not args.profile_only and ((step+1)%cfg.get('val_every',500)==0 or last):
                if ema:
                    with ema.average_parameters(): metrics=evaluate(model,val,device,cfg.get('val_steps',4),cfg.get('val_limit',32),amp=cfg.get('amp',True))
                else: metrics=evaluate(model,val,device,cfg.get('val_steps',4),cfg.get('val_limit',32),amp=cfg.get('amp',True))
                metrics['step']=step+1
                with (output/'validation.jsonl').open('a') as f: f.write(json.dumps(metrics)+'\n')
                print(json.dumps({'validation':metrics}),flush=True)
                if metrics['masked_mse']<best:
                    best=metrics['masked_mse']
                    if ema:
                        with ema.average_parameters(): save_atomic({'weights':weights_module(model,cfg['method']).state_dict(),'step':step+1,'config':cfg,'validation':metrics},output/'best.pt')
                    else: save_atomic({'weights':weights_module(model,cfg['method']).state_dict(),'step':step+1,'config':cfg,'validation':metrics},output/'best.pt')
                save_atomic({'weights':weights_module(model,cfg['method']).state_dict(),
                             'optimizer':optimizer.state_dict(),'ema':ema.state_dict() if ema else None,
                             'step':step+1,'best':best,'config':cfg},latest)
    (output/('PROFILE_COMPLETE.json' if args.profile_only else 'TRAINING_COMPLETE.json')).write_text(json.dumps({'updates':cfg['updates'],'seconds_this_session':time.monotonic()-start,'best_masked_mse':best if math.isfinite(best) else None},indent=2)+'\n')

if __name__=='__main__': main()
