"""Use official LBM / I2SB networks, losses and sampling primitives.

Adaptation: paired watermark inputs replace synthetic holes. No target or alpha
map is available to the spatial amplitude heuristic at training or inference.
"""
import importlib.util
import logging
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]

def spatial_amplitude(image, mask, latent_shape, mode):
    """Normalize map power over mask support; global and masked are distinct controls."""
    support = F.adaptive_max_pool2d(mask.float(), latent_shape)
    if mode == 'global': return torch.ones_like(support)
    if mode == 'masked': return support
    # Local input contrast is a heuristic for visible texture, NOT oracle opacity.
    gray = image.float().mean(1,keepdim=True)
    mean = F.avg_pool2d(gray,5,1,2)
    variance = (F.avg_pool2d(gray.square(),5,1,2)-mean.square()).clamp_min(0)
    texture = F.adaptive_avg_pool2d(variance.sqrt(),latent_shape)
    raw = support * (0.25 + 0.75 / (1 + 10 * texture))
    if mode == 'shuffled':
        # Permute values only inside the mask: preserves support and power.
        raw = raw.clone()
        for i in range(len(raw)):
            where = support[i].bool()
            values = raw[i][where]
            raw[i][where] = values[torch.randperm(values.numel(),device=raw.device)]
    elif mode != 'spatial': raise ValueError(mode)
    rms = (raw.square().sum((1,2,3),keepdim=True)/support.sum((1,2,3),keepdim=True).clamp_min(1)).sqrt()
    return raw/rms.clamp_min(1e-8)

class LBMAdapter(nn.Module):
    def __init__(self, sigma=.005, noise_mode='global', pixel_weight=10., pixel_loss='lpips', pretrained=True):
        super().__init__()
        sys.path.insert(0,str(ROOT/'vendor/LBM/src'))
        from diffusers import UNet2DConditionModel
        file=ROOT/'vendor/LBM/examples/training/train_lbm_surface.py'
        spec=importlib.util.spec_from_file_location('upstream_lbm_training',file)
        module=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        # The official builder only needs pipe.unet; avoid loading unused text encoders.
        class UNetOnly:
            @staticmethod
            def from_pretrained(path,torch_dtype):
                if pretrained:
                    unet=UNet2DConditionModel.from_pretrained(path,subfolder='unet',torch_dtype=torch_dtype)
                else:
                    unet=UNet2DConditionModel.from_config(UNet2DConditionModel.load_config(path,subfolder='unet')).to(torch_dtype)
                return SimpleNamespace(unet=unet)
        module.StableDiffusionXLPipeline=UNetOnly
        self.model=module.get_model(backbone_signature=str(ROOT/'weights/sdxl'),
            source_key='input',target_key='target',mask_key='valid',
            bridge_noise_sigma=sigma,pixel_loss_weight=pixel_weight,pixel_loss_type=pixel_loss,
            timestep_sampling='custom_timesteps',selected_timesteps=[250,500,750,1000],prob=[.25]*4)
        self.model.denoiser.float()
        self.model.denoiser.enable_gradient_checkpointing()
        self.model.pixel_loss_max_size=512
        if self.model.lpips_loss is not None:
            self.model.lpips_loss.float().eval().requires_grad_(False)
        self.sigma=sigma
        self.noise_mode=noise_mode

    def train(self,mode=True):
        super().train(mode)
        self.model.vae.eval()
        if self.model.lpips_loss is not None: self.model.lpips_loss.eval()
        return self

    def trainable(self): return self.model.denoiser.parameters()

    def forward(self,batch):
        if self.noise_mode == 'global':
            return self.model(batch)
        model=self.model
        with torch.no_grad():
            z=model.vae.encode(batch['target'].to(torch.bfloat16))
            zs=model.vae.encode(batch['input'].to(torch.bfloat16))
        timestep=model._timestep_sampling(len(z),z.device)
        t=model._get_sigmas(model.training_noise_scheduler,timestep,device=z.device)
        amp=spatial_amplitude(batch['input'],batch['mask'],z.shape[-2:],self.noise_mode)
        xt=t*zs+(1-t)*z+self.sigma*amp*(t*(1-t)).sqrt()*torch.randn_like(z)
        pred=model.denoiser(sample=xt,timestep=timestep,conditioning=model._get_conditioning(batch))
        valid=F.adaptive_avg_pool2d(batch['valid'],z.shape[-2:]).ge(1).expand_as(z)
        latent=model.latent_loss(pred,(zs-z).detach(),valid).mean()
        pix=model.pixel_loss(xt-t*pred,batch['target'],batch['valid'].bool()).mean() if model.pixel_loss_weight else latent.new_zeros(())
        return {'loss':latent+model.pixel_loss_weight*pix,'latent_recon_loss':latent,'pixel_recon_loss':pix}

    @torch.no_grad()
    def sample(self,batch,steps):
        model=self.model
        z=model.vae.encode(batch['input'].to(torch.bfloat16))
        if self.noise_mode == 'global':
            return model.sample(z,num_steps=steps,conditioner_inputs=batch)
        scheduler=model.sampling_noise_scheduler
        scheduler.set_timesteps(sigmas=np.linspace(1,1/steps,steps))
        amp=spatial_amplitude(batch['input'],batch['mask'],z.shape[-2:],self.noise_mode)
        cond=model._get_conditioning(batch)
        sample=z
        for i,t in enumerate(scheduler.timesteps):
            pred=model.denoiser(sample=sample,timestep=t.to(z.device).repeat(len(z)),conditioning=cond)
            sample=scheduler.step(pred,t,sample,return_dict=False)[0]
            if i<steps-1:
                tnext=scheduler.timesteps[i+1].to(z.device).repeat(len(z))
                s=model._get_sigmas(scheduler,tnext,device=z.device)
                sample=sample+self.sigma*amp*(s*(1-s)).sqrt()*torch.randn_like(sample)
            sample=sample.to(z.dtype)
        return model.vae.decode(sample)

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
        model=LBMAdapter(config.get('sigma',.005),config.get('noise_mode','global'),
                         config.get('pixel_weight',10.),config.get('pixel_loss','lpips'),pretrained and not initialization)
    if initialization:
        state=torch.load(initialization,map_location='cpu',weights_only=False,mmap=True)
        module=model.net if config['method']=='i2sb' else model.model.denoiser
        module.load_state_dict(state['weights'])
    return model
