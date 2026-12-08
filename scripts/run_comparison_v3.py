"""Pretrained -> bounded fine-tune -> identical test/validation curves.

This supersedes run_suite.py. Spatial ablations and 20k-update jobs are disabled.
FLUX access is supplied by the user through the server's Hugging Face login.
"""
import fcntl,json,os,shutil,subprocess,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; os.chdir(ROOT)
OUT=ROOT/'runs/comparison'; OUT.mkdir(parents=True,exist_ok=True)
PY=str(ROOT/'.venv/bin/python')
ENV=dict(os.environ,CUDA_VISIBLE_DEVICES='0',OMP_NUM_THREADS='4',WANDB_MODE='disabled')
FLUX_ENV=dict(ENV,PYTHONPATH=str(ROOT/'.cache/flux-deps')+':'+str(ROOT))
METHODS=['lbm','i2sb','flux-fill']
DEADLINE=time.monotonic()+48*3600

def atomic(path,data):
    p=Path(path); p.parent.mkdir(parents=True,exist_ok=True); t=p.with_suffix('.partial')
    t.write_text(json.dumps(data,indent=2)+'\n'); t.replace(p)

def status(phase,**kwargs):
    atomic(OUT/'status.json',dict(phase=phase,updated_unix=time.time(),**kwargs))
    print(phase,kwargs,flush=True)

def wait_for(test,phase):
    while not test():
        if time.monotonic()>DEADLINE: raise TimeoutError(phase)
        status(phase); time.sleep(30)

def command(args,log,env=ENV):
    with (ROOT/'logs'/log).open('a') as f:
        subprocess.run(args,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)

def evaluate(stage,name,nfe,split):
    folder=OUT/stage/(f'{name}-nfe{nfe}' if split=='test' else f'{name}-nfe{nfe}-validation')
    if (folder/'COMPLETE').exists(): return
    if folder.exists(): raise RuntimeError(f'Partial inference needs inspection: {folder}')
    manifest='data/prepared/pilot-restored/benchmark.jsonl' if split=='test' else 'data/prepared/phase2/comparison-val64.jsonl'
    args=[PY,'-u','-m','src.sota.evaluate','--method','flux-fill' if name=='flux-fill' else 'sota',
          '--manifest',manifest,'--output',str(folder),'--size','512','--steps',str(nfe),
          '--seed','42','--seed-mode','fixed','--warmup','1','--warmup-mode','first-image']
    if name=='flux-fill':
        if stage=='finetuned': args+=['--flux-lora','runs/short/flux-fill/best']
    else:
        checkpoint=f'weights/ready-wrapped/{name}.pt' if stage=='pretrained' else f'runs/short/{name}/best.pt'
        args+=['--checkpoint',checkpoint]
    if split=='validation': args+=['--no-png']
    status('inference',stage=stage,model=name,nfe=nfe,split=split)
    command(args,f'comparison-{stage}-{name}-{nfe}-{split}.log',FLUX_ENV if name=='flux-fill' else ENV)

def main():
    with (OUT/'coordinator.lock').open('a') as master_lock:
        fcntl.flock(master_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        # Prepare a fixed validation subset before any method selection.
        from src.sota.train import validation_indices
        rows=[json.loads(line) for line in Path('data/prepared/phase2/mixed-val.jsonl').read_text().splitlines()]
        selected=[rows[i] for i in validation_indices(rows,64,10007)]
        val_path=Path('data/prepared/phase2/comparison-val64.jsonl')
        val_path.write_text(''.join(json.dumps(r)+'\n' for r in selected))
        from huggingface_hub import hf_hub_url,get_hf_file_metadata
        from huggingface_hub.errors import GatedRepoError,HfHubHTTPError
        def flux_access():
            try:
                get_hf_file_metadata(hf_hub_url('black-forest-labs/FLUX.1-Fill-dev','ae.safetensors',
                       revision='7326a96224b2513681b5d97281c83af967926bb6'),timeout=30)
                return True
            except (GatedRepoError,HfHubHTTPError,ConnectionError): return False
        if not Path('results/flux-assets.json').exists():
            wait_for(flux_access,'waiting_for_user_hf_access')
            status('downloading_flux')
            command([PY,'-u','scripts/fetch_flux.py'],'fetch-flux.log',FLUX_ENV)
        def previous_done():
            p=OUT/'pretrained-status.json'
            if not p.exists(): return False
            state=json.loads(p.read_text())
            if state['phase']=='failed': raise RuntimeError(state)
            return state['phase']=='available_models_complete'
        wait_for(previous_done,'waiting_for_available_pretrained_evaluations')
        with (OUT/'gpu_measurement.lock').open('a') as gpu_lock:
            fcntl.flock(gpu_lock,fcntl.LOCK_EX)
            steps={name:[1,2,4,8,16,32] for name in METHODS}; steps['flux-fill']+=[50]
            for name in METHODS:
                for nfe in steps[name]:
                    if name=='flux-fill': evaluate('pretrained',name,nfe,'test')
                    evaluate('pretrained',name,nfe,'validation')
            atomic(OUT/'PRETRAINED_COMPLETE.json',{'models':METHODS,'test_count':108,'validation_curve_count':64})
            # All before measurements finish before any new adaptation begins.
            wait_for(lambda:shutil.disk_usage(ROOT).free>=100*1024**3,'waiting_for_100GiB_training_headroom')
            status('short_finetuning',updates=1000,effective_batch=8)
            running=[]
            for gpu,name in enumerate(['lbm','i2sb']):
                output=Path('runs/short')/name
                if (output/'TRAINING_COMPLETE.json').exists(): continue
                args=[PY,'-u','-m','src.sota.train','--config',f'configs/short/{name}.json','--output',str(output)]
                if (output/'latest.pt').exists(): args+=['--resume']
                log=(ROOT/f'logs/short-{name}.log').open('a')
                proc=subprocess.Popen(args,env=dict(ENV,CUDA_VISIBLE_DEVICES=str(gpu)),stdout=log,stderr=subprocess.STDOUT)
                running.append((name,proc,log))
            while running:
                for name,proc,log in list(running):
                    code=proc.poll()
                    if code is not None:
                        log.close(); running.remove((name,proc,log))
                        if code: raise RuntimeError(f'{name} short fine-tuning failed: {code}')
                if running: time.sleep(20)
            profile=Path('runs/profile/flux-short')
            if not (profile/'PROFILE_COMPLETE.json').exists():
                if profile.exists(): raise RuntimeError('Partial Flux profile needs inspection')
                status('profiling_flux_lora')
                command([PY,'-u','scripts/train_flux_short.py','--output',str(profile),'--updates','3','--profile-only'],
                        'profile-flux-short.log',FLUX_ENV)
            output=Path('runs/short/flux-fill')
            if not (output/'TRAINING_COMPLETE.json').exists():
                args=[PY,'-u','scripts/train_flux_short.py','--output',str(output),'--updates','1000']
                if (output/'latest.pt').exists(): args+=['--resume']
                status('short_finetuning',model='flux-fill',updates=1000,effective_batch=8,method='LoRA rank 16')
                command(args,'short-flux-fill.log',FLUX_ENV)
            for name in METHODS:
                for nfe in steps[name]:
                    evaluate('finetuned',name,nfe,'test'); evaluate('finetuned',name,nfe,'validation')
            status('summarizing')
            command([PY,'scripts/summarize_comparison_v3.py'],'summarize-comparison-v3.log')
            atomic(OUT/'COMPLETE.json',{'models':METHODS,'pretrained_and_finetuned':True,'spatial_ablations_started':False})
            status('complete',report='results/comparison-v3/REPORT.md')

if __name__=='__main__':
    import sys
    sys.path.insert(0,str(ROOT))
    try: main()
    except Exception as e:
        status('needs_attention',error=repr(e)); raise
