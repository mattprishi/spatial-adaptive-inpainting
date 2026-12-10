"""Wrap official checkpoint weights without changing their predictions or training them."""
import hashlib,json,pickle,sys
from pathlib import Path
import torch
from safetensors.torch import load_file
ROOT=Path(__file__).resolve().parents[2]; sys.path.insert(0,str(ROOT))
from src.sota.models import build_model

def main():
    out=ROOT/'weights/ready-wrapped'; out.mkdir(exist_ok=True)
    report={}
    (ROOT/'results/sota/preparation').mkdir(parents=True,exist_ok=True)
    historical=json.loads((ROOT/'results/sota/sota_comparison/experiment.json').read_text())['provenance']['ready-sota-provenance']
    for name in ['lbm','i2sb']:
        output=out/f'{name}.pt'
        cfg=dict(method=name,size=512,seed=42,amp=name!='i2sb',sigma=.005,pixel_weight=0.)
        if output.exists(): raise ValueError(f'Wrapped checkpoint already exists: {output}; use the existing artifacts or move them before reconversion')
        if name=='i2sb':
            source=ROOT/'weights/i2sb-ready/latest.pt'
            with source.open('rb') as f: digest=hashlib.file_digest(f,'sha256').hexdigest()
            if digest!=historical[name]['source_sha256']: raise ValueError('I2SB source checksum mismatch')
            opt=pickle.load((ROOT/'weights/i2sb-ready/options.pkl').open('rb'))
            assert opt.interval==1000 and not opt.cond_x1 and opt.t0==1e-4 and opt.T==1.
            cfg.update(beta_max=opt.beta_max,ot_ode=opt.ot_ode,inpaint_boundary=True,clip_denoise=opt.clip_denoise,
                       pretrained_task=opt.corrupt,pretrained_resolution=opt.image_size)
            if not output.exists():
                state=torch.load(source,map_location='cpu',weights_only=False,mmap=True)
                model=build_model(cfg,pretrained=False)
                model.net.load_state_dict(state['net'])
                shadow=state['ema']['shadow_params']; params=list(model.net.parameters())
                assert len(params)==len(shadow)
                with torch.no_grad():
                    for p,s in zip(params,shadow):
                        assert p.shape==s.shape
                        p.copy_(s)
                torch.save({'weights':model.net.state_dict(),'config':cfg,'step':0,'provenance':'official EMA checkpoint; no project training'},output)
                del model,state,shadow,params
        else:
            source=ROOT/'weights/lbm-relighting/model.safetensors'
            with source.open('rb') as f: digest=hashlib.file_digest(f,'sha256').hexdigest()
            if digest!=historical[name]['source_sha256']: raise ValueError('LBM source checksum mismatch')
            cfg.update(pretrained_task='relighting; out-of-task transfer for watermark removal',
                       pretrained_revision='9bd5091f1768acac248528738c11c064cdc83b9c')
            if not output.exists():
                state=load_file(str(source),device='cpu')
                model=build_model(cfg,pretrained=False)
                current=model.model.state_dict()
                vae_keys=[k for k in state if k.startswith('vae.')]
                assert vae_keys
                different=[k for k in vae_keys if k not in current or not torch.equal(state[k].to(current[k].dtype),current[k])]
                assert not different,f'Published VAE differs from local frozen VAE: {different[:3]}'
                weights={k[len('denoiser.'):]:v for k,v in state.items() if k.startswith('denoiser.')}
                model.model.denoiser.load_state_dict(weights,strict=True)
                torch.save({'weights':weights,'config':cfg,'step':0,'provenance':'official relighting denoiser; unchanged frozen SDXL VAE'},output)
                del model,state,current,weights
        with source.open('rb') as f: source_hash=hashlib.file_digest(f,'sha256').hexdigest()
        report[name]={'source_path':str(source),'source_sha256':source_hash,'wrapped_checkpoint':str(output),'config':cfg}
        print('READY_WRAPPED',name,flush=True)
    (ROOT/'results/sota/preparation/ready-sota-provenance.json').write_text(json.dumps(report,indent=2)+'\n')

if __name__=='__main__': main()
