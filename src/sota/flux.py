"""Official FLUX.1 Fill pipeline, shared fixed prompt for before/after comparison."""
import torch
PROMPT='natural photo, clean background'
GUIDANCE=30.
MAX_SEQUENCE_LENGTH=512
REVISION='7326a96224b2513681b5d97281c83af967926bb6'

def load_flux_predictor(model_path,lora_path,steps,device):
    from diffusers import FluxFillPipeline
    pipe=FluxFillPipeline.from_pretrained(model_path,torch_dtype=torch.bfloat16)
    if lora_path: pipe.load_lora_weights(str(lora_path))
    pipe.to(device); pipe.set_progress_bar_config(disable=True)
    def predict(image,mask):
        return pipe(prompt=PROMPT,image=image,mask_image=mask,height=image.height,width=image.width,
                    guidance_scale=GUIDANCE,num_inference_steps=steps,max_sequence_length=MAX_SEQUENCE_LENGTH,
                    generator=torch.Generator(device=device).manual_seed(torch.initial_seed())).images[0]
    return predict,{'repo':'black-forest-labs/FLUX.1-Fill-dev','revision':REVISION,'steps':steps,
                    'guidance':GUIDANCE,'prompt':PROMPT,'max_sequence_length':MAX_SEQUENCE_LENGTH,
                    'precision':'bfloat16','lora':str(lora_path) if lora_path else None}
