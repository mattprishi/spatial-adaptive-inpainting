"""Check real Diffusers/PEFT adapter behavior without downloading gated weights."""
import torch
import pytest
peft=pytest.importorskip('peft',minversion='0.13.2')
from diffusers import FluxTransformer2DModel
from peft import LoraConfig
from peft.utils import get_peft_model_state_dict,set_peft_model_state_dict

def test_fill_lora_is_identity_at_init_and_trains_only_adapters():
    torch.set_num_threads(2); torch.manual_seed(42)
    net=FluxTransformer2DModel(in_channels=384,out_channels=64,num_layers=1,num_single_layers=1,
         attention_head_dim=16,num_attention_heads=2,joint_attention_dim=16,pooled_projection_dim=8,
         guidance_embeds=True,axes_dims_rope=(4,6,6))
    net.requires_grad_(False).eval()
    kwargs=dict(hidden_states=torch.randn(1,16,384),encoder_hidden_states=torch.randn(1,8,16),
                pooled_projections=torch.randn(1,8),timestep=torch.tensor([.5]),guidance=torch.tensor([30.]),
                txt_ids=torch.zeros(8,3),img_ids=torch.zeros(16,3),return_dict=False)
    with torch.no_grad(): before=net(**kwargs)[0]
    net.add_adapter(LoraConfig(r=4,lora_alpha=4,init_lora_weights='gaussian',
              target_modules=['to_q','to_k','to_v','to_out.0','add_q_proj','add_k_proj','add_v_proj','to_add_out']))
    with torch.no_grad(): after=net(**kwargs)[0]
    torch.testing.assert_close(before,after,rtol=0,atol=0)
    trained=[(n,p) for n,p in net.named_parameters() if p.requires_grad]
    assert trained and all('lora_' in n for n,p in trained)
    opt=torch.optim.AdamW([p for _,p in trained],lr=.01)
    net.train(); net.enable_gradient_checkpointing()
    loss=net(**kwargs)[0].square().mean(); loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum()>0 for _,p in trained)
    opt.step(); state={k:v.detach().clone() for k,v in get_peft_model_state_dict(net).items()}
    net.eval()
    with torch.no_grad(): expected=net(**kwargs)[0]
    assert not torch.equal(before,expected)
    for _,p in trained: p.data.zero_()
    set_peft_model_state_dict(net,state)
    with torch.no_grad(): restored=net(**kwargs)[0]
    torch.testing.assert_close(expected,restored,rtol=0,atol=0)
