"""Explicit architecture from pinned LBM train_lbm_surface.get_model.

Weights are loaded separately by the adapter/converter. No upstream functions
are monkey-patched and no training-example command line is imported.
"""
import torch
from diffusers import FlowMatchEulerDiscreteScheduler
from lbm.models.embedders import ConditionerWrapper
from lbm.models.lbm import LBMConfig, LBMModel
from lbm.models.unets import DiffusersUNet2DCondWrapper
from lbm.models.vae import AutoencoderKLDiffusers, AutoencoderKLDiffusersConfig


def create_lbm(backbone, sigma, pixel_weight, pixel_loss):
    backbone = str(backbone)
    vae = AutoencoderKLDiffusers(AutoencoderKLDiffusersConfig(
        version=backbone, subfolder="vae", tiling_size=(128, 128)))
    vae.freeze()
    vae.to(torch.bfloat16)
    denoiser = DiffusersUNet2DCondWrapper(
        in_channels=4, out_channels=4, center_input_sample=False,
        flip_sin_to_cos=True, freq_shift=0,
        down_block_types=["DownBlock2D", "CrossAttnDownBlock2D", "CrossAttnDownBlock2D"],
        mid_block_type="UNetMidBlock2DCrossAttn",
        up_block_types=["CrossAttnUpBlock2D", "CrossAttnUpBlock2D", "UpBlock2D"],
        only_cross_attention=False, block_out_channels=[320, 640, 1280],
        layers_per_block=2, downsample_padding=1, mid_block_scale_factor=1,
        dropout=0., act_fn="silu", norm_num_groups=32, norm_eps=1e-5,
        cross_attention_dim=[320, 640, 1280], transformer_layers_per_block=[1, 2, 10],
        reverse_transformer_layers_per_block=None, encoder_hid_dim=None,
        encoder_hid_dim_type=None, attention_head_dim=[5, 10, 20],
        num_attention_heads=None, dual_cross_attention=False, use_linear_projection=True,
        class_embed_type=None, addition_embed_type=None, addition_time_embed_dim=None,
        num_class_embeds=None, upcast_attention=None, resnet_time_scale_shift="default",
        resnet_skip_time_act=False, resnet_out_scale_factor=1.,
        time_embedding_type="positional", time_embedding_dim=None,
        time_embedding_act_fn=None, timestep_post_act=None, time_cond_proj_dim=None,
        conv_in_kernel=3, conv_out_kernel=3, projection_class_embeddings_input_dim=None,
        attention_type="default", class_embeddings_concat=False,
        mid_block_only_cross_attention=None, cross_attention_norm=None,
        addition_embed_type_num_heads=64,
    ).to(torch.bfloat16)
    config = LBMConfig(
        ucg_keys=None, source_key="input", target_key="target", mask_key="valid",
        latent_loss_weight=1., latent_loss_type="l2", pixel_loss_type=pixel_loss,
        pixel_loss_weight=pixel_weight, timestep_sampling="custom_timesteps",
        logit_mean=0., logit_std=1., selected_timesteps=[250, 500, 750, 1000],
        prob=[.25]*4, bridge_noise_sigma=sigma,
    )
    return LBMModel(
        config, denoiser=denoiser, vae=vae,
        conditioner=ConditionerWrapper(conditioners=[]),
        training_noise_scheduler=FlowMatchEulerDiscreteScheduler.from_pretrained(backbone, subfolder="scheduler"),
        sampling_noise_scheduler=FlowMatchEulerDiscreteScheduler.from_pretrained(backbone, subfolder="scheduler"),
    ).to(torch.bfloat16)
