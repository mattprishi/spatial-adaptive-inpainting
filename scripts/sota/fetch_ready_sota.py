"""Download official ready checkpoints; no training or inference."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
from huggingface_hub import snapshot_download
ROOT=Path(__file__).resolve().parents[2]

def lbm():
    p=ROOT/'weights/lbm-relighting'
    snapshot_download('jasperai/LBM_relighting',revision='9bd5091f1768acac248528738c11c064cdc83b9c',local_dir=p,
                      allow_patterns=['*.yaml','config.json','model.safetensors','README.md'],max_workers=2)
    print('LBM_READY_DOWNLOADED',flush=True)

def i2sb():
    p=ROOT/'weights/i2sb-ready'; p.mkdir(exist_ok=True)
    subprocess.run([str(ROOT/'.venv/bin/python'),'-m','gdown','--folder','1WGYzrxO-t4Q6XadgwWdUuh6Ue966LYKw','-O',str(p)],check=True)
    print('I2SB_READY_DOWNLOADED',flush=True)

if __name__=='__main__':
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures=[pool.submit(fn) for fn in [lbm,i2sb]]
        for f in futures: f.result()
