"""Run pretrained inpainting baselines on a JSONL manifest."""

import argparse
import json
from itertools import islice
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from PIL import Image


LAMA = "https://github.com/enesmsahin/simple-lama-inpainting/releases/download/v0.1.0/big-lama.pt"
BRUSHNET_REPO = "TencentARC/BrushNet"
BRUSHNET_FOLDER = "data/ckpt/segmentation_mask_brushnet_ckpt"
BRUSHNET_BASE = "stable-diffusion-v1-5/stable-diffusion-v1-5"
SDXL_MODELS = {
    "sdxl-inpaint": "diffusers/stable-diffusion-xl-1.0-inpainting-0.1",
    "sdxl-turbo": "stabilityai/sdxl-turbo",
}
STEPS = {"sdxl-inpaint": 20, "brushnet": 50, "sdxl-turbo": 4}
GUIDANCE = {"sdxl-inpaint": 8.0, "brushnet": 7.5, "sdxl-turbo": 0.0}
STRENGTH = {"sdxl-inpaint": 0.99, "sdxl-turbo": 1.0}


def load_lama(checkpoint, device):
    if checkpoint is None:
        cache = Path(torch.hub.get_dir()) / "checkpoints" / "big-lama.pt"
        if not cache.exists():
            cache.parent.mkdir(parents=True, exist_ok=True)
            torch.hub.download_url_to_file(LAMA, str(cache))
        checkpoint = cache
    model = torch.jit.load(str(checkpoint), map_location=device).eval()

    def predict(image, mask):
        pixels = torch.from_numpy(np.array(image)).permute(2, 0, 1)[None]
        area = torch.from_numpy(np.array(mask))[None, None]
        result = model(pixels.to(device, torch.float32) / 255, area.to(device, torch.float32) / 255)
        array = result[0].permute(1, 2, 0).mul(255).round().clamp(0, 255).byte().cpu().numpy()
        return Image.fromarray(array)

    return predict


def load_brushnet(checkpoint, base, dtype):
    from diffusers import BrushNetModel, StableDiffusionBrushNetPipeline, UniPCMultistepScheduler
    from huggingface_hub import hf_hub_download

    if checkpoint is None:
        # The authors publish this checkpoint in their demo Space.
        for name in ("config.json", "diffusion_pytorch_model.safetensors"):
            path = hf_hub_download(BRUSHNET_REPO, f"{BRUSHNET_FOLDER}/{name}", repo_type="space")
        checkpoint = str(Path(path).parent)
    brushnet = BrushNetModel.from_pretrained(checkpoint, torch_dtype=dtype, use_safetensors=True)
    local_fp16 = (Path(base) / 'unet/diffusion_pytorch_model.fp16.safetensors').exists()
    kwargs = {"variant": "fp16"} if dtype == torch.float16 and (base == BRUSHNET_BASE or local_fp16) else {}
    pipe = StableDiffusionBrushNetPipeline.from_pretrained(
        base, brushnet=brushnet, torch_dtype=dtype, low_cpu_mem_usage=False,
        safety_checker=None, requires_safety_checker=False, **kwargs,
    )
    pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config)
    return pipe


def load_diffusion(args, config, device):
    from diffusers import __version__

    config["diffusers"] = __version__
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    if args.model == "brushnet":
        config["safety_checker"] = False
        pipe = load_brushnet(args.checkpoint, config["base_model"], dtype)
    else:
        from diffusers import StableDiffusionXLInpaintPipeline

        kwargs = {"variant": "fp16"} if device.type == "cuda" and args.checkpoint is None else {}
        pipe = StableDiffusionXLInpaintPipeline.from_pretrained(
            config["checkpoint"], torch_dtype=dtype, use_safetensors=True, add_watermarker=False, **kwargs
        )

    config["scheduler"] = type(pipe.scheduler).__name__
    if args.offload:
        pipe.enable_model_cpu_offload(gpu_id=device.index or 0)
    else:
        pipe.to(device)
    pipe.set_progress_bar_config(disable=True)

    def predict(image, mask):
        kwargs = {
            "prompt": args.prompt,
            "num_inference_steps": config["steps"],
            "guidance_scale": config["guidance"],
            "generator": torch.Generator(device=device).manual_seed(args.seed),
            "height": image.height,
            "width": image.width,
        }
        if args.model == "brushnet":
            # BrushNet samples its conditioning VAE from the global Torch generator.
            torch.manual_seed(args.seed)
            masked = Image.composite(Image.new("RGB", image.size), image, mask)
            return pipe(image=masked, mask=mask.convert("RGB"), **kwargs).images[0]
        return pipe(image=image, mask_image=mask, strength=config["strength"], **kwargs).images[0]

    return predict


def read_sample(folder, row):
    with Image.open(folder / row["input"]) as source:
        image = source.convert("RGB")
    with Image.open(folder / row["mask"]) as source:
        mask = source.convert("L").point(lambda value: 255 if value >= 128 else 0)
    if image.size != mask.size:
        raise ValueError(f"{row['id']}: input {image.size} and mask {mask.size} differ")
    return image, mask


def restore(predict, image, mask, size):
    scale = size / max(image.size)
    model_size = tuple(max(1, round(side * scale)) for side in image.size)
    working_image = image.resize(model_size, Image.Resampling.LANCZOS)
    if scale < 1:
        working_mask = mask.resize(model_size, Image.Resampling.BOX).point(lambda value: 255 if value else 0)
    else:
        working_mask = mask.resize(model_size, Image.Resampling.NEAREST)
    width, height = model_size
    padding = ((0, -height % 64), (0, -width % 64))
    if padding[0][1] or padding[1][1]:
        working_image = Image.fromarray(np.pad(np.asarray(working_image), (*padding, (0, 0)), mode="edge"))
        working_mask = Image.fromarray(np.pad(np.asarray(working_mask), padding))
    restored = predict(working_image, working_mask).crop((0, 0, width, height))
    restored = restored.resize(image.size, Image.Resampling.LANCZOS)
    return Image.composite(restored, image, mask)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["lama", *STEPS], required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--size", type=int, default=512, help="Model resolution on the longest side.")
    parser.add_argument("--steps", type=int, help="Scheduler steps before strength is applied.")
    parser.add_argument("--guidance", type=float)
    parser.add_argument("--strength", type=float)
    parser.add_argument("--prompt", default="natural photo, clean background")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--offload", action="store_true", help="Use model CPU offload for diffusion.")
    parser.add_argument("--checkpoint", help="LaMa TorchScript path or diffusion checkpoint override.")
    parser.add_argument("--base-model", help="Diffusers-format SD 1.5 checkpoint for BrushNet.")
    args = parser.parse_args()

    if args.size < 64 or args.size % 64 or args.warmup < 0 or (args.limit is not None and args.limit < 1):
        parser.error("--size must be a positive multiple of 64, --warmup nonnegative, and --limit positive")
    metadata = args.output / "run.json"
    if metadata.exists():
        parser.error(f"Use a fresh output directory. A run already exists in {args.output}")
    device = torch.device(args.device)
    if args.offload and device.type != "cuda":
        parser.error("--offload requires a CUDA device")
    if args.strength is not None and args.model not in STRENGTH:
        parser.error("--strength applies to the SDXL models")
    steps = args.steps if args.steps is not None else STEPS.get(args.model)
    strength = args.strength if args.strength is not None else STRENGTH.get(args.model)
    if steps is not None and steps < 1:
        parser.error("--steps must be positive")
    if strength is not None and (not 0 < strength <= 1 or int(steps * strength) < 1):
        parser.error("--strength must be in (0, 1] and leave at least one denoising step")

    with args.manifest.open() as file:
        rows = list(islice((json.loads(line) for line in file if line.strip()), args.limit))
    ids = [row["id"] for row in rows]
    if not ids or len(set(ids)) != len(ids) or any(Path(id_).name != id_ or id_ in {"", ".", ".."} for id_ in ids):
        parser.error("Manifest must contain nonempty, unique file names as IDs")

    config = {
        **vars(args),
        "manifest": str(args.manifest),
        "output": str(args.output),
        "steps": steps,
        "effective_steps": int(steps * strength) if strength is not None else steps,
        "guidance": args.guidance if args.guidance is not None else GUIDANCE.get(args.model),
        "strength": strength,
        "base_model": args.base_model or (BRUSHNET_BASE if args.model == "brushnet" else None),
        "checkpoint": args.checkpoint or SDXL_MODELS.get(
            args.model, LAMA if args.model == "lama" else f"{BRUSHNET_REPO}/{BRUSHNET_FOLDER}"
        ),
        "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
    }
    predict = load_lama(args.checkpoint, device) if args.model == "lama" else load_diffusion(args, config, device)
    args.output.mkdir(parents=True, exist_ok=True)
    with metadata.open("x") as file:
        file.write(json.dumps(config, indent=2) + "\n")

    image, mask = read_sample(args.manifest.parent, rows[0])
    for _ in range(args.warmup):
        restore(predict, image, mask, args.size)
    with (args.output / "timings.jsonl").open("w") as timings:
        for row in rows:
            image, mask = read_sample(args.manifest.parent, row)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            start = perf_counter()
            result = restore(predict, image, mask, args.size)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            seconds = perf_counter() - start
            path = args.output / f"{row['id']}.png"
            temporary = path.with_suffix(".tmp")
            result.save(temporary, format="PNG")
            temporary.replace(path)
            timings.write(json.dumps({"id": row["id"], "seconds": seconds}) + "\n")
            timings.flush()


if __name__ == "__main__":
    main()

