"""Download pinned upstream weights and data; no GPU work."""
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import subprocess
import urllib.request
from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parents[2]

def sdxl():
    repo = 'stabilityai/stable-diffusion-xl-base-1.0'
    revision = '462165984030d82259a11f4367a4eed129e94a7b'
    path = snapshot_download(repo, revision=revision, local_dir=str(ROOT / 'weights/sdxl'),
        allow_patterns=['vae/config.json', 'vae/diffusion_pytorch_model.safetensors',
                        'scheduler/scheduler_config.json', 'model_index.json'], max_workers=2)
    return {'repo': repo, 'revision': revision, 'path': path}

def adm():
    p = ROOT / 'weights/adm/256x256_diffusion_uncond.pt'
    p.parent.mkdir(parents=True, exist_ok=True)
    url = 'https://openaipublic.blob.core.windows.net/diffusion/jul-2021/256x256_diffusion_uncond.pt'
    if not p.exists():
        urllib.request.urlretrieve(url, str(p)+'.partial')
        Path(str(p)+'.partial').replace(p)
    return {'url': url, 'bytes': p.stat().st_size}

def clwd():
    p = ROOT / 'data/raw/CLWD.rar'
    p.parent.mkdir(parents=True, exist_ok=True)
    if not p.exists():
        subprocess.run([str(ROOT/'.venv/bin/python'), '-m', 'gdown',
                        '17y1gkUhIV6rZJg1gMG-gzVMnH27fm4Ij', '-O', str(p)+'.partial'], check=True)
        Path(str(p)+'.partial').replace(p)
    return {'gdrive_id': '17y1gkUhIV6rZJg1gMG-gzVMnH27fm4Ij', 'bytes': p.stat().st_size}

if __name__ == '__main__':
    output = ROOT / 'results/sota/preparation/assets.json'
    output.parent.mkdir(parents=True,exist_ok=True)
    failures=[]
    result = json.loads(output.read_text()) if output.exists() else {}
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = {pool.submit(fn): name for name, fn in [('sdxl', sdxl), ('adm', adm), ('clwd', clwd)]}
        for f in as_completed(futures):
            name = futures[f]
            try: result[name] = f.result()
            except Exception as e:
                result[name] = {'error': str(e)}
                failures.append(name)
            output.write_text(json.dumps(result, indent=2)+'\n')
            print(name, result[name], flush=True)

    if failures: raise RuntimeError(f"Downloads failed: {failures}")
