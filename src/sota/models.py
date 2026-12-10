"""Use official LBM / I2SB networks, losses and sampling primitives.

Adaptation: paired watermark inputs replace synthetic holes. Both adapters retain the official global bridge objective and sampler.
"""
import logging
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]

class LBMAdapter(nn.Module):
    def __init__(self, sigma=.005, pixel_weight=10., pixel_loss='lpips', pretrained=True):
        super().__init__()
        sys.path.insert(0,str(ROOT/'vendor/LBM/src'))
        from .lbm_factory import create_lbm
        self.model=create_lbm(ROOT/'weights/sdxl', sigma, pixel_weight, pixel_loss)
        self.model.denoiser.float()
        self.model.denoiser.enable_gradient_checkpointing()
        self.model.pixel_loss_max_size=512
        if self.model.lpips_loss is not None:
            self.model.lpips_loss.float().eval().requires_grad_(False)
        self.sigma=sigma

    def train(self,mode=True):
        super().train(mode)
        self.model.vae.eval()
        if self.model.lpips_loss is not None: self.model.lpips_loss.eval()
        return self

    def trainable(self): return self.model.denoiser.parameters()

    def forward(self,batch):
        return self.model(batch)

    @torch.no_grad()
    def sample(self,batch,steps):
        z=self.model.vae.encode(batch['input'].to(torch.bfloat16))
        return self.model.sample(z,num_steps=steps,conditioner_inputs=batch)

class I2SBAdapter(nn.Module):
    def __init__(self, beta_max=.3, pretrained=True, ot_ode=False, inpaint_boundary=False, clip_denoise=True):
        super().__init__()
        self.ot_ode=ot_ode
        self.inpaint_boundary=inpaint_boundary
        self.clip_denoise=clip_denoise
        sys.path.insert(0,str(ROOT/'vendor/I2SB'))
        from i2sb.ckpt_util import download_adm_image256_uncond_ckpt
        from i2sb.network import Image256Net
        from i2sb.diffusion import Diffusion
        from i2sb.runner import make_beta_schedule
        folder=ROOT/'weights/adm'
        download_adm_image256_uncond_ckpt(str(folder))
        self.net=Image256Net(logging.getLogger('i2sb'),torch.linspace(1e-4,1,1000)*1000,
                            cond=False,pretrained_adm=pretrained,ckpt_dir=str(folder))
        betas=make_beta_schedule(1000,linear_end=beta_max/1000)
        self.diffusion=Diffusion(np.concatenate([betas[:500],np.flip(betas[:500])]),'cpu')

    def to(self,*args,**kwargs):
        super().to(*args,**kwargs)
        device=next(self.net.parameters()).device
        self.net.noise_levels=self.net.noise_levels.to(device)
        self.diffusion.device=device
        for k,v in vars(self.diffusion).items():
            if isinstance(v,torch.Tensor): setattr(self.diffusion,k,v.to(device))
        return self

    def trainable(self): return self.net.parameters()

    def forward(self,batch):
        x0,x1=batch['target'].float(),batch['input'].float()
        if self.inpaint_boundary:
            x1=(1-batch['mask'])*x1+batch['mask']*torch.randn_like(x1)
        step=torch.randint(0,1000,(len(x0),),device=x0.device)
        xt=self.diffusion.q_sample(step,x0,x1,ot_ode=self.ot_ode)
        label=(xt-x0)/self.diffusion.get_std_fwd(step,xdim=x0.shape[1:])
        pred=self.net(xt,step)
        valid=batch['valid']*batch['mask'] if self.inpaint_boundary else batch['valid']
        loss=((pred-label.detach()).square()*valid).mean()
        return {'loss':loss}

    @torch.no_grad()
    def sample(self,batch,steps):
        from i2sb.util import space_indices
        x1=batch['input'].float()
        mask=batch['mask'] if self.inpaint_boundary else None
        if mask is not None: x1=(1-mask)*x1+mask*torch.randn_like(x1)
        def pred(xt,t):
            ts=torch.full((len(xt),),t,device=xt.device,dtype=torch.long)
            output=xt-self.diffusion.get_std_fwd(ts,xdim=xt.shape[1:])*self.net(xt,ts)
            return output.clamp(-1,1) if self.clip_denoise else output
        # Only the final state is copied to CPU by the upstream sampler.
        xs,_=self.diffusion.ddpm_sampling(space_indices(1000,steps+1),pred,x1,mask=mask,
                                         ot_ode=self.ot_ode,log_steps=[0],verbose=False)
        return xs[:,0].to(x1.device)

def build_model(config,pretrained=True):
    initialization=config.get('initialization_checkpoint') if pretrained else None
    if config['method']=='i2sb':
        model=I2SBAdapter(config.get('beta_max',.3),pretrained and not initialization,
                         config.get('ot_ode',False),config.get('inpaint_boundary',False),config.get('clip_denoise',True))
    else:
        model=LBMAdapter(config.get('sigma',.005),
                         config.get('pixel_weight',10.),config.get('pixel_loss','lpips'),pretrained and not initialization)
    if initialization:
        state=torch.load(initialization,map_location='cpu',weights_only=False,mmap=True)
        module=model.net if config['method']=='i2sb' else model.model.denoiser
        module.load_state_dict(state['weights'])
    return model
