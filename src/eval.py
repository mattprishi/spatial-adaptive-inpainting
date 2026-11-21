"""Evaluate paired watermark removal on the original image grid."""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
from skimage.metrics import structural_similarity


def read_jsonl(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def read_image(path, mode):
    with Image.open(path) as image:
        return np.asarray(image.convert(mode))


def load_lpips(device):
    import lpips
    import torch

    model = lpips.LPIPS(net="alex", verbose=False).to(device)

    def score(prediction, target):
        images = [
            torch.from_numpy(image).permute(2, 0, 1).unsqueeze(0).to(device)
            for image in (prediction, target)
        ]
        with torch.inference_mode():
            return model(*images, normalize=True).item()

    return score


def image_metrics(prediction, target, mask, lpips_score):
    error = np.abs(prediction - target)
    masked = error[mask]
    outside = error[~mask]
    short_side = min(mask.shape)
    window = min(7, short_side if short_side % 2 else short_side - 1)
    return {
        "mse": (error**2).mean(),
        "ssim": structural_similarity(
            target, prediction, data_range=1.0, channel_axis=-1, win_size=window
        ),
        "lpips_alex": lpips_score(prediction, target) if lpips_score else None,
        "masked_mse": (masked**2).mean() if masked.size else None,
        "masked_mae": masked.mean() if masked.size else None,
        "outside_mae": outside.mean() if outside.size else None,
    }


def psnr(mse):
    # Average image MSE before taking logs so exact matches remain in the aggregate.
    if mse is None:
        return None
    return -10 * math.log10(mse) if mse else "inf"


def summarize(results):
    available = [scores for _, scores in results if scores is not None]

    def values(key):
        return [scores[key] for scores in available if scores.get(key) is not None]

    def mean(key):
        scores = values(key)
        return float(np.mean(scores)) if scores else None

    seconds = values("seconds")
    latency = None
    if seconds:
        latency = {
            "mean": round(1000 * np.mean(seconds), 3),
            "p50": round(1000 * np.percentile(seconds, 50), 3),
            "p95": round(1000 * np.percentile(seconds, 95), 3),
        }
    return {
        "requested": len(results),
        "available": len(available),
        "paired_requested": sum(row["target"] is not None for row, _ in results),
        "evaluated": len(values("mse")),
        "missing_predictions": [row["id"] for row, scores in results if scores is None],
        "psnr_db": psnr(mean("mse")),
        "ssim": mean("ssim"),
        "lpips_alex": mean("lpips_alex"),
        "masked_psnr_db": psnr(mean("masked_mse")),
        "masked_mae": mean("masked_mae"),
        "outside_mae": mean("outside_mae"),
        "mask_fraction": mean("mask_fraction"),
        "timed": len(seconds),
        "latency_ms": latency,
    }


def evaluate(args):
    rows = read_jsonl(args.manifest)
    if not rows or len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Manifest must contain at least one row and unique IDs")
    root = args.manifest.parent
    timing_path = args.predictions / "timings.jsonl" if args.predictions else None
    timings = {}
    if timing_path and timing_path.is_file():
        timings = {row["id"]: float(row["seconds"]) for row in read_jsonl(timing_path)}
        if any(not math.isfinite(seconds) or seconds < 0 for seconds in timings.values()):
            raise ValueError(f"Invalid duration in {timing_path}")

    groups = defaultdict(list)
    results = []
    lpips_score = None
    for row in rows:
        image_id = row["id"]
        prediction_path = (
            args.predictions / f"{image_id}.png" if args.predictions else root / row["input"]
        )
        scores = None
        if args.predictions is None or prediction_path.is_file():
            prediction = read_image(prediction_path, "RGB")
            mask = read_image(root / row["mask"], "L") >= 128
            if prediction.shape[:2] != mask.shape:
                raise ValueError(f"Prediction and mask sizes differ for {image_id}")
            scores = {"mask_fraction": mask.mean(), "seconds": timings.get(image_id)}
            if row["target"] is not None:
                target = read_image(root / row["target"], "RGB")
                if prediction.shape != target.shape:
                    raise ValueError(f"Prediction and reference sizes differ for {image_id}")
                if min(mask.shape) < (3 if args.skip_lpips else 32):
                    raise ValueError(f"Image is too small for the selected metrics: {image_id}")
                if not args.skip_lpips and lpips_score is None:
                    lpips_score = load_lpips(args.device)
                scores.update(image_metrics(
                    prediction.astype(np.float32) / 255,
                    target.astype(np.float32) / 255,
                    mask,
                    lpips_score,
                ))
        result = row, scores
        results.append(result)
        groups[row.get("dataset", "unknown")].append(result)

    return {
        "all": summarize(results),
        "by_dataset": {name: summarize(group) for name, group in sorted(groups.items())},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, help="Omit to score the watermarked inputs")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu", help="Device for LPIPS")
    parser.add_argument("--skip-lpips", action="store_true")
    args = parser.parse_args()

    metrics = evaluate(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n")
    counts = metrics["all"]
    print(
        f"Available {counts['available']}/{counts['requested']}, "
        f"paired scores {counts['evaluated']}/{counts['paired_requested']}. {args.output}"
    )


if __name__ == "__main__":
    main()
