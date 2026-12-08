"""Run available ready models and historical baselines on the frozen pilot.
No training. Flux is run separately once access is available.
"""
import fcntl,json,os,subprocess,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; os.chdir(ROOT)
OUT=ROOT/'runs/comparison'; OUT.mkdir(parents=True,exist_ok=True)
PY=str(ROOT/'.venv/bin/python')

def status(**data):
    p=OUT/'pretrained-status.json'; t=p.with_suffix('.partial')
    t.write_text(json.dumps(dict(updated_unix=time.time(),**data),indent=2)+'\n'); t.replace(p)

def main():
    with (OUT/'gpu_measurement.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',OMP_NUM_THREADS='4',WANDB_MODE='disabled')
        jobs=[(name,n) for name in ['i2sb','lbm'] for n in [1,2,4,8,16,32]]
        jobs += [(name,4) for name in ['input','lama','sdxl-inpaint','sdxl-turbo','brushnet']]
        for name,nfe in jobs:
            jobid=f'{name}-nfe{nfe}' if name in ['i2sb','lbm'] else name
            output=OUT/'pretrained'/jobid
            if (output/'COMPLETE').exists(): continue
            if output.exists(): raise RuntimeError(f'Incomplete evaluation needs inspection: {output}')
            if name in ['i2sb','lbm']:
                checkpoint=ROOT/f'weights/ready-wrapped/{name}.pt'
                while not (ROOT/'results/ready-sota-provenance.json').exists():
                    status(phase='waiting_for_ready_weights',model=name); time.sleep(20)
                method='sota'
            else: method=name
            if name not in ['i2sb','lbm','input']:
                while not (ROOT/'results/BASELINE_ASSETS_COMPLETE').exists():
                    status(phase='waiting_for_baseline_weights',model=name); time.sleep(20)
            memory=[int(v) for v in subprocess.check_output(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True).splitlines()]
            if any(m>1024 for m in memory): raise RuntimeError(f'GPU occupied before latency run: {memory}')
            status(phase='inference',job=jobid)
            command=[PY,'-u','-m','src.sota.evaluate','--method',method,
                     '--manifest','data/prepared/pilot-restored/benchmark.jsonl','--output',str(output),
                     '--size','512','--steps',str(nfe),'--seed','42','--seed-mode','fixed',
                     '--warmup','1','--warmup-mode','first-image']
            if name in ['i2sb','lbm']: command+=['--checkpoint',str(checkpoint)]
            elif name!='input': command+=['--baseline-assets','results/baseline-assets.json']
            run_env=dict(env)
            if name=='brushnet': run_env['PYTHONPATH']=str(ROOT/'.cache/BrushNet/src')+':'+str(ROOT/'.cache/brush-deps')
            with (ROOT/f'logs/pretrained-{jobid}.log').open('a') as log:
                subprocess.run(command,env=run_env,stdout=log,stderr=subprocess.STDOUT,check=True)
            print('EVALUATED',jobid,flush=True)
        status(phase='available_models_complete',pending='FLUX.1 Fill access and evaluation')

if __name__=='__main__':
    try: main()
    except Exception as e:
        status(phase='failed',error=repr(e)); raise
