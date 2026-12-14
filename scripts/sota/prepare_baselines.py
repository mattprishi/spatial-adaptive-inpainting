"""Pin/download baseline assets after training; no GPU usage."""
import hashlib
import json
from pathlib import Path
import shutil
import urllib.request
from huggingface_hub import snapshot_download

ROOT=Path(__file__).resolve().parents[2]

def main():
    destination=ROOT/'weights/baselines'; destination.mkdir(exist_ok=True)
    manifest=ROOT/'results/sota/preparation/baseline-assets.json'
    manifest.parent.mkdir(parents=True,exist_ok=True)
    data=json.loads(manifest.read_text()) if manifest.exists() else {}
    historical=json.loads((ROOT/'results/baselines.json').read_text())['checkpoint_versions']
    revisions={name:historical[name]['revision'] for name in ['sdxl-inpaint','sdxl-turbo','brushnet']}
    revisions['brushnet-base']=historical['brushnet']['base_model_revision']
    for name,item in data.items():
        if name in revisions and item.get('revision')!=revisions[name]:
            raise RuntimeError(f'{name}: cached revision differs from the historical baseline')
        if name=='lama' and item.get('complete') and item.get('sha256')!=historical['lama']['sha256']:
            raise RuntimeError('Cached LaMa checksum differs from the historical baseline')
    if shutil.disk_usage(ROOT).free<50*1024**3: raise RuntimeError('Baseline downloads need 50 GiB free headroom')
    for name,repo in [('sdxl-inpaint','diffusers/stable-diffusion-xl-1.0-inpainting-0.1'),('sdxl-turbo','stabilityai/sdxl-turbo'),('brushnet-base','stable-diffusion-v1-5/stable-diffusion-v1-5')]:
        if data.get(name,{}).get('complete'): continue
        revision=revisions[name]
        data[name]={'repo':repo,'revision':revision,'path':str(destination/name)}
        manifest.write_text(json.dumps(data,indent=2)+'\n')
        patterns=['*.json','*.txt','*.model','*.fp16.safetensors']
        if name=='brushnet-base': patterns=['*.json','*.txt','*.model','*.safetensors']
        snapshot_download(repo,revision=revision,local_dir=destination/name,allow_patterns=patterns,max_workers=4)
        data[name]['complete']=True; manifest.write_text(json.dumps(data,indent=2)+'\n')
    if not data.get('brushnet',{}).get('complete'):
        repo='TencentARC/BrushNet'; folder='data/ckpt/segmentation_mask_brushnet_ckpt'
        revision=revisions['brushnet']
        data['brushnet']={'repo':repo,'revision':revision,'path':str(destination/'brushnet'/folder),'base_path':data['brushnet-base']['path'],'base_revision':data['brushnet-base']['revision']}
        manifest.write_text(json.dumps(data,indent=2)+'\n')
        snapshot_download(repo,repo_type='space',revision=revision,local_dir=destination/'brushnet',allow_patterns=[folder+'/config.json',folder+'/diffusion_pytorch_model.safetensors'],max_workers=2)
        data['brushnet']['complete']=True; manifest.write_text(json.dumps(data,indent=2)+'\n')
    if not data.get('lama',{}).get('complete'):
        url='https://github.com/enesmsahin/simple-lama-inpainting/releases/download/v0.1.0/big-lama.pt'
        path=destination/'big-lama.pt'; partial=path.with_suffix('.partial')
        urllib.request.urlretrieve(url,partial)
        with partial.open('rb') as f: digest=hashlib.file_digest(f,'sha256').hexdigest()
        if digest!=historical['lama']['sha256']:
            raise RuntimeError('Downloaded LaMa checksum differs from the historical baseline')
        partial.replace(path)
        data['lama']={'url':url,'path':str(path),'sha256':digest,'complete':True}
        manifest.write_text(json.dumps(data,indent=2)+'\n')
    (ROOT/'results/sota/preparation/BASELINE_ASSETS_COMPLETE').touch()

if __name__=='__main__': main()
