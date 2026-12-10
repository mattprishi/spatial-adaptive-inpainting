"""Content identities for fixed splits and safe evaluation reuse."""
import hashlib
import importlib.metadata
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SPLITS = ROOT / "data/sota/splits/bridges-20261207.jsonl"


def file_sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_split(rows, split, frozen=SPLITS):
    expected = [(r["id"], r.get("target_sha256")) for line in Path(frozen).read_text().splitlines()
                if (r := json.loads(line))["split"] == split]
    actual = [(r["id"], r.get("target_sha256")) for r in rows]
    if not expected or actual != expected:
        raise ValueError(f"{split}: IDs, order or clean-image hashes differ from the frozen experiment")


def evaluation_identity(options):
    # Hash actual files: a replaced image under the same ID must invalidate reuse.
    manifest = Path(options["manifest"])
    rows = [json.loads(line) for line in manifest.read_text().splitlines() if line.strip()]
    if options.get("limit"):
        rows = rows[:options["limit"]]
    identities = []
    for row in rows:
        item = {key: value for key, value in row.items() if key not in ["input", "mask", "target", "alpha"]}
        item["files"] = {key: file_sha256(manifest.parent / row[key])
                         for key in ["input", "mask", "target", "alpha"] if row.get(key)}
        identities.append(item)
    settings = {k: v for k, v in options.items() if k not in ["output", "manifest", "checkpoint", "baseline_assets"]}
    for key in ["checkpoint", "baseline_assets"]:
        if options.get(key):
            settings[key + "_sha256"] = file_sha256(options[key])
    assets = []
    if options.get("method") == "sota":
        assets += list((ROOT/"weights/sdxl/vae").glob("*"))
        assets += list((ROOT/"weights/sdxl/scheduler").glob("*"))
    elif options.get("baseline_assets"):
        baseline = json.loads(Path(options["baseline_assets"]).read_text()).get(options["method"], {})
        for key in ["path", "base_path"]:
            if baseline.get(key):
                path = Path(baseline[key])
                assets.extend([path] if path.is_file() else path.rglob("*"))
    settings["asset_sha256"] = {str(p.relative_to(ROOT) if p.is_relative_to(ROOT) else p):file_sha256(p)
                                for p in sorted(set(assets)) if p.is_file() and ".cache" not in p.parts}
    sources = list((ROOT / "src/sota").glob("*.py")) + [ROOT / "src/eval.py", ROOT / "src/baselines/run.py"]
    versions = {}
    for package in ["torch", "diffusers", "numpy", "pillow", "scikit-image", "lpips", "transformers"]:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    payload = {"settings": settings, "data": identities, "versions": versions,
               "code": {str(p.relative_to(ROOT)): file_sha256(p) for p in sorted(sources)}}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()


def completed_run(folder, identity):
    folder = Path(folder)
    if not folder.exists():
        return False
    marker = folder / "COMPLETE"
    if not marker.exists():
        raise ValueError(f"Incomplete evaluation {folder}; use a fresh output directory")
    try:
        completion = json.loads(marker.read_text())
        rows = [json.loads(line) for line in (folder / "per_image.jsonl").read_text().splitlines()]
        if (not isinstance(completion, dict) or completion.get("identity") != identity
                or completion.get("count") != len(rows) or not (folder / "metrics.json").is_file()):
            raise ValueError("identity/count mismatch")
    except (ValueError, OSError) as exc:
        raise ValueError(f"Cannot reuse {folder}: data, code, options or checkpoint changed; use a fresh output directory") from exc
    return True
