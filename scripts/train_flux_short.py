"""Bounded FLUX.1 Fill LoRA adaptation; no full 12B optimizer state.

Uses the official Fill mask packing and frozen VAE/text encoders. Uniform
training indices over the shifted flow scheduler; target is noise minus clean
latent. Final inference keeps full prompt encoding, as in the before run.
"""
import argparse,gc,hashlib,json,math,sys,time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data._utils.collate import default_collate
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
from src.sota.dataset import Pairs
from src.sota.train import seed_all,to_device,save_atomic,validation_indices
from src.sota.flux import PROMPT,GUIDANCE,MAX_SEQUENCE_LENGTH,REVISION


def main():
    from diffusers import FluxFillPipeline,FlowMatchEulerDiscreteScheduler
    from diffusers.pipelines.flux.pipeline_flux_fill import calculate_shift
    from peft import LoraConfig
    from peft.utils import get_peft_model_state_dict,set_peft_model_state_dict
    p=argparse.ArgumentParser(); p.add_argument('--output',type=Path,required=True)
    p.add_argument('--updates',type=int,default=1000); p.add_argument('--resume',action='store_true')
    p.add_argument('--profile-only',action='store_true'); a=p.parse_args()
    output=a.output; output.mkdir(parents=True,exist_ok=True)
    latest=output/'latest.pt'
    if (output/'config.json').exists() and not a.resume: raise RuntimeError('Run exists; inspect before resume')
    torch.set_num_threads(4); torch.cuda.set_device(0); device=torch.device('cuda:0'); seed_all(42)
    cfg={'method':'flux-fill','revision':REVISION,'size':512,'seed':42,'updates':a.updates,'batch_size':8,'microbatch':1,
         'lr':1e-4,'lora_rank':16,'lora_alpha':16,'precision':'bfloat16 + fp32 adapter weights',
         'prompt':PROMPT,'guidance':GUIDANCE,'max_sequence_length':MAX_SEQUENCE_LENGTH,
         'train_manifest':'data/prepared/phase2/mixed-train.jsonl','val_manifest':'data/prepared/phase2/mixed-val.jsonl',
         'val_every':250,'val_steps':4,'val_limit':64}
    for key in ['train_manifest','val_manifest']: cfg[key+'_sha256']=hashlib.sha256((ROOT/cfg[key]).read_bytes()).hexdigest()
    cfg['code_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    if a.resume:
        previous=json.loads((output/'config.json').read_text())
        assert all(previous[k]==v for k,v in cfg.items() if k!='updates')
    (output/'config.json').write_text(json.dumps(cfg,indent=2)+'\n')
    train=Pairs(ROOT/cfg['train_manifest'],512); val=Pairs(ROOT/cfg['val_manifest'],512)
    assert not {r['target_sha256'] for r in train.rows}&{r['target_sha256'] for r in val.rows}
    pipe=FluxFillPipeline.from_pretrained(ROOT/'weights/flux-fill',torch_dtype=torch.bfloat16).to(device)
    assert pipe.vae.config.latent_channels==16 and pipe.vae_scale_factor==8
    assert pipe.transformer.config.in_channels==384 and pipe.transformer.config.out_channels==64
    pipe.set_progress_bar_config(disable=True)
    for model in [pipe.transformer,pipe.vae,pipe.text_encoder,pipe.text_encoder_2]: model.requires_grad_(False).eval()
    del model
    with torch.no_grad():
        prompt,pooled,txt_ids=pipe.encode_prompt(prompt=PROMPT,prompt_2=None,device=device,num_images_per_prompt=1,
                                               max_sequence_length=MAX_SEQUENCE_LENGTH)
    pipe.text_encoder=None; pipe.text_encoder_2=None; gc.collect(); torch.cuda.empty_cache()
    pipe.transformer.add_adapter(LoraConfig(r=16,lora_alpha=16,init_lora_weights='gaussian',
                                           target_modules=['to_q','to_k','to_v','to_out.0','add_q_proj','add_k_proj','add_v_proj','to_add_out']))
    pipe.transformer.enable_gradient_checkpointing()
    params=[p for p in pipe.transformer.parameters() if p.requires_grad]
    for param in params: param.data=param.data.float()
    optimizer=torch.optim.AdamW(params,lr=cfg['lr'],weight_decay=0.,fused=True)
    scheduler=FlowMatchEulerDiscreteScheduler.from_config(pipe.scheduler.config)
    mu=calculate_shift(1024,scheduler.config.base_image_seq_len,scheduler.config.max_image_seq_len,
                       scheduler.config.base_shift,scheduler.config.max_shift)
    scheduler.set_timesteps(1000,device=device,sigmas=np.linspace(1,.001,1000),mu=mu)
    sigmas=scheduler.sigmas.to(device); timesteps=scheduler.timesteps.to(device)
    img_ids=pipe._prepare_latent_image_ids(1,32,32,device,torch.bfloat16)
    start_step=0; best=float('inf')
    if a.resume:
        state=torch.load(latest,map_location='cpu',weights_only=False)
        set_peft_model_state_dict(pipe.transformer,state['adapter'])
        optimizer.load_state_dict(state['optimizer']); start_step=state['step']; best=state['best']
        del state
    print(json.dumps({'event':'MODEL_READY','trainable_parameters':sum(p.numel() for p in params),'train':len(train),'val':len(val)}),flush=True)
    def adapter_state(): return {k:v.detach().cpu() for k,v in get_peft_model_state_dict(pipe.transformer).items()}
    def validate(step):
        pipe.transformer.eval(); errors=[]
        selected=validation_indices(val.rows,64,10007)
        with torch.no_grad(),torch.random.fork_rng(devices=[0]):
            for i in selected:
                seed_all(10007+i); b=to_device(default_collate([val[i]]),device)
                pred=pipe(prompt_embeds=prompt,pooled_prompt_embeds=pooled,image=b['input'],mask_image=b['mask'],
                          height=512,width=512,guidance_scale=GUIDANCE,num_inference_steps=4,output_type='pt').images
                pred=(pred.float().clamp(0,1)*255).round()/255
                target=(b['target']+1)/2; mask=b['mask'].bool().expand_as(pred)
                if mask.any(): errors.append((pred-target).square()[mask].mean().item())
        pipe.transformer.train()
        mse=float(np.mean(errors))
        return {'step':step,'masked_mse':mse,'masked_psnr_db':-10*math.log10(max(mse,1e-12)),
                'n':len(errors),'steps':4,'sample_ids':[val.rows[i]['id'] for i in selected]}
    begin=time.monotonic()
    with (output/'train.jsonl').open('a') as log:
        for step in range(start_step,a.updates):
            tick=time.monotonic(); seed_all(42*1000003+step)
            indices=np.random.default_rng(42*1000003+step).integers(0,len(train),size=8)
            pipe.transformer.train(); optimizer.zero_grad(set_to_none=True); total=0.
            for i in indices:
                b=to_device(default_collate([train[int(i)]]),device)
                with torch.no_grad():
                    clean=pipe.vae.encode(b['target'].to(torch.bfloat16)).latent_dist.sample()
                    clean=(clean-pipe.vae.config.shift_factor)*pipe.vae.config.scaling_factor
                    mask,masked=pipe.prepare_mask_latents(b['mask'],(b['input']*(1-b['mask'])).to(torch.bfloat16),
                            1,16,1,512,512,torch.bfloat16,device,None)
                    conditioning=torch.cat((masked,mask),dim=-1)
                    noise=torch.randn_like(clean); index=torch.randint(0,1000,(1,),device=device)
                    sigma=sigmas[index].view(1,1,1,1)
                    xt=((1-sigma)*clean+sigma*noise).to(torch.bfloat16)
                    packed=pipe._pack_latents(xt,1,16,64,64)
                    target=pipe._pack_latents(noise-clean,1,16,64,64)
                    valid=pipe._pack_latents(F.avg_pool2d(b['valid'],8).repeat(1,16,1,1),1,16,64,64)
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    pred=pipe.transformer(hidden_states=torch.cat((packed,conditioning),dim=2),
                         timestep=timesteps[index].to(torch.bfloat16)/1000,
                         guidance=torch.full((1,),GUIDANCE,device=device,dtype=torch.float32),
                         pooled_projections=pooled,encoder_hidden_states=prompt,txt_ids=txt_ids,img_ids=img_ids,return_dict=False)[0]
                    loss=((pred.float()-target.float()).square()*valid).mean()/8
                if not torch.isfinite(loss): raise FloatingPointError(f'Nonfinite loss at {step}')
                loss.backward(); total+=loss.item()
            norm=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True); optimizer.step(); torch.cuda.synchronize()
            event={'step':step+1,'loss':total,'grad_norm':float(norm),'seconds':time.monotonic()-tick,
                   'peak_allocated_gb':torch.cuda.max_memory_allocated()/1e9}
            log.write(json.dumps(event)+'\n'); log.flush()
            if step<5 or (step+1)%10==0: print(json.dumps(event),flush=True)
            if not a.profile_only and ((step+1)%250==0 or step+1==a.updates):
                metrics=validate(step+1)
                with (output/'validation.jsonl').open('a') as f: f.write(json.dumps(metrics)+'\n')
                if metrics['masked_mse']<best:
                    best=metrics['masked_mse']; temporary=output/'best-writing'
                    FluxFillPipeline.save_lora_weights(temporary,transformer_lora_layers=adapter_state())
                    best_dir=output/'best'; best_dir.mkdir(exist_ok=True)
                    (temporary/'pytorch_lora_weights.safetensors').replace(best_dir/'pytorch_lora_weights.safetensors')
                    (best_dir/'validation.json').write_text(json.dumps(metrics,indent=2)+'\n')
                save_atomic({'adapter':adapter_state(),'optimizer':optimizer.state_dict(),'step':step+1,'best':best,'config':cfg},latest)
    marker='PROFILE_COMPLETE.json' if a.profile_only else 'TRAINING_COMPLETE.json'
    (output/marker).write_text(json.dumps({'updates':a.updates,'seconds_this_session':time.monotonic()-begin,
                                          'best_masked_mse':best if math.isfinite(best) else None},indent=2)+'\n')

if __name__=='__main__': main()
