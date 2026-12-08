"""Short LBM/I2SB adaptation and matched before/after curves; FLUX is deferred."""
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from run_comparison_v3 import OUT, PY, ENV, atomic, command, evaluate, status

METHODS = ['lbm', 'i2sb']
STEPS = [1, 2, 4, 8, 16, 32]

def main():
    with (OUT/'coordinator.lock').open('a') as coordinator:
        fcntl.flock(coordinator, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with (OUT/'gpu_measurement.lock').open('a') as gpu_lock:
            fcntl.flock(gpu_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if shutil.disk_usage(ROOT).free < 100*1024**3:
                raise RuntimeError('Need 100 GiB free before starting both training jobs')
            memory = [int(x) for x in subprocess.check_output(
                ['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True).splitlines()]
            if len(memory) < 2 or any(x > 1024 for x in memory[:2]):
                raise RuntimeError(f'The two training GPUs are not free: {memory}')
            from src.sota.train import validation_indices
            rows = [json.loads(x) for x in Path('data/prepared/phase2/mixed-val.jsonl').read_text().splitlines()]
            selected = [rows[i] for i in validation_indices(rows,64,10007)]
            Path('data/prepared/phase2/comparison-val64.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in selected))
            for name in METHODS:
                for nfe in STEPS:
                    if not (OUT/'pretrained'/f'{name}-nfe{nfe}'/'COMPLETE').exists():
                        raise RuntimeError(f'Missing pretrained test measurement: {name} {nfe}')
            configs = [json.loads(Path(f'configs/short/{name}.json').read_text()) for name in METHODS]
            for field in ['updates','batch_size','seed','size','train_manifest','val_manifest','val_every','val_limit','val_steps']:
                if configs[0][field] != configs[1][field]:
                    raise RuntimeError(f'Unmatched training protocol: {field}')
            atomic(OUT/'active-scope.json',{'models':METHODS,'deferred':['flux-fill'],'updates':1000,
                  'effective_batch':8,'pretrained_test_complete':True,
                  'validation_curve_timing':'evaluated after training from unchanged pretrained weights; no test-based checkpoint selection'})
            running=[]
            try:
                for gpu,name in enumerate(METHODS):
                    output=Path('runs/short')/name
                    if (output/'TRAINING_COMPLETE.json').exists(): continue
                    args=[PY,'-u','-m','src.sota.train','--config',f'configs/short/{name}.json','--output',str(output)]
                    if (output/'latest.pt').exists(): args+=['--resume']
                    log=(ROOT/f'logs/short-{name}.log').open('a')
                    proc=subprocess.Popen(args,env=dict(ENV,CUDA_VISIBLE_DEVICES=str(gpu)),stdout=log,stderr=subprocess.STDOUT)
                    running.append((name,proc,log))
                status('short_finetuning',models=METHODS,updates=1000,effective_batch=8,
                       processes={name:proc.pid for name,proc,_ in running},flux='deferred_by_user')
                while running:
                    for name,proc,log in list(running):
                        code=proc.poll()
                        if code is not None:
                            log.close(); running.remove((name,proc,log))
                            if code: raise RuntimeError(f'{name} short fine-tuning failed: {code}')
                    if running: time.sleep(10)
            finally:
                for _,proc,log in running:
                    if proc.poll() is None: proc.terminate()
                    proc.wait(); log.close()
            # Latencies are measured serially with both training jobs finished.
            for stage in ['finetuned','pretrained']:
                for name in METHODS:
                    for nfe in STEPS:
                        if stage=='finetuned': evaluate(stage,name,nfe,'test')
                        evaluate(stage,name,nfe,'validation')
            status('summarizing',models=METHODS,flux='deferred_by_user')
            command([PY,'scripts/summarize_comparison_v3.py','--models',*METHODS],'summarize-comparison-v3.log')
            atomic(OUT/'COMPLETE.json',{'models':METHODS,'deferred':['flux-fill'],
                   'pretrained_and_finetuned':True,'spatial_ablations_started':False})
            status('complete',models=METHODS,flux='deferred_by_user',report='results/comparison-v3/REPORT.md')

if __name__=='__main__':
    try: main()
    except Exception as e:
        status('needs_attention',models=METHODS,error=repr(e)); raise
