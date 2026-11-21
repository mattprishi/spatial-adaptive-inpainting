import argparse
import json
import math
import random
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from io import BytesIO
from itertools import islice
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from urllib.parse import urlencode
from urllib.request import urlopen
from xml.etree import ElementTree
from zipfile import ZipFile

from PIL import Image, ImageChops, ImageDraw, ImageFont, ImageOps


OTR_REVISION = "8eaa09981b92966d4df1d283111d8b182944c602"
PITA_REVISION = "4a5080abe962329e8bffa866972fd5a300621eca"
PITA_VIEWER_REVISION = "d3a05708127598d5fb58146d4d1010213133def3"
CLWD_FILE = "17y1gkUhIV6rZJg1gMG-gzVMnH27fm4Ij"
ABO_BUCKET = "https://amazon-berkeley-objects.s3.amazonaws.com"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}


def read_image(source, mode="RGB", exif=False):
    with Image.open(source) as image:
        return (ImageOps.exif_transpose(image) if exif else image).convert(mode)


def clwd(args, rng):
    source = args.source or Path("data/raw/CLWD")
    root = source / args.split
    if args.download and not root.is_dir():
        archive = source.parent / "CLWD.rar"
        archive.parent.mkdir(parents=True, exist_ok=True)
        if not archive.is_file():
            subprocess.run([sys.executable, "-m", "gdown", CLWD_FILE, "-O", str(archive)], check=True)
        with TemporaryDirectory(dir=source.parent) as temp:
            subprocess.run(["bsdtar", "-xf", str(archive), "-C", temp, f"CLWD/{args.split}/*"], check=True)
            source.mkdir(exist_ok=True)
            (Path(temp) / "CLWD" / args.split).rename(root)
    files = sorted((root / "Watermarked_image").glob("*.jpg"))
    if not files:
        raise FileNotFoundError(f"No CLWD images in {root / 'Watermarked_image'}. Use --download or --source.")
    rng.shuffle(files)
    for path in files:
        png = f"{path.stem}.png"
        target = read_image(root / "Watermark_free_image" / path.name)
        mask = read_image(root / "Mask" / png, "L").point(lambda x: 255 if x else 0)
        alpha_path = root / "Alpha" / png
        alpha = read_image(alpha_path, "L") if alpha_path.is_file() else None
        yield path.stem, read_image(path), target, mask, alpha


def hf_rows(args):
    if args.viewer:
        yield from viewer_rows(args)
        return

    from pyarrow.parquet import ParquetFile

    if args.source:
        files, open_file = [args.source], open
    else:
        from huggingface_hub import HfFileSystem

        fs = HfFileSystem()
        if args.dataset == "otr":
            pattern = f"datasets/cyberagent/OTR@{OTR_REVISION}/data/{args.split}-*.parquet"
        else:
            pattern = f"datasets/bastienp/visible-watermark-pita@{PITA_REVISION}/default/{args.split}/*.parquet"
        files, open_file = sorted(fs.glob(pattern)), fs.open
        if not files:
            raise FileNotFoundError(pattern)

    image_fields = ("image", "gt_image") if args.dataset == "otr" else ("image",)
    columns = ["id", *image_fields] + (["bbox"] if args.dataset == "pita" else [])
    for path in files:
        with open_file(path, "rb") as source, ParquetFile(source, pre_buffer=False) as parquet:
            # Keep reads synchronous when --limit stops partway through a shard.
            for batch in parquet.iter_batches(batch_size=16, columns=columns, use_threads=False):
                for row in batch.to_pylist():
                    for field in image_fields:
                        row[field] = read_image(BytesIO(row[field]["bytes"]))
                    yield row


def viewer_rows(args):
    repo = "cyberagent/OTR" if args.dataset == "otr" else "bastienp/visible-watermark-pita"
    revision = OTR_REVISION if args.dataset == "otr" else PITA_VIEWER_REVISION

    def load_images(row):
        for field in ("image", "gt_image") if args.dataset == "otr" else ("image",):
            url = row[field]["src"]
            if f"/--/{revision}/--/" not in url:
                raise ValueError(f"{repo} viewer revision has changed. Omit --viewer to use the pinned Parquet files.")
            with urlopen(url, timeout=60) as response:
                row[field] = read_image(BytesIO(response.read()))
        return row

    with ThreadPoolExecutor(max_workers=8) as pool:
        offset, length = 0, args.limit
        while True:
            query = urlencode(dict(dataset=repo, config="default", split=args.split, offset=offset, length=length))
            with urlopen(f"https://datasets-server.huggingface.co/rows?{query}", timeout=60) as response:
                page = json.load(response)
            rows = [item["row"] for item in page["rows"]]
            if not rows:
                return
            yield from pool.map(load_images, rows)
            offset += len(rows)
            if offset >= page["num_rows_total"]:
                return
            length = min(8, args.limit)


def otr(args, _rng):
    for row in hf_rows(args):
        image, target = row["image"], row["gt_image"]
        if image.size != target.size:
            raise ValueError(f"OTR {row['id']}: source and ground truth dimensions differ")
        red, green, blue = ImageChops.difference(image, target).split()
        mask = ImageChops.lighter(ImageChops.lighter(red, green), blue).point(lambda x: 255 if x else 0)
        yield str(row["id"]), image, target, mask, None


def pita(args, _rng):
    for row in hf_rows(args):
        image = row["image"]
        x, y, width, height = row["bbox"]
        mask = Image.new("L", image.size)
        ImageDraw.Draw(mask).rectangle((
            math.floor(x - width / 2), math.floor(y - height / 2),
            math.ceil(x + width / 2) - 1, math.ceil(y + height / 2) - 1,
        ), fill=255)
        yield str(row["id"]), image, None, mask, None


def photos(source, rng):
    if source.is_dir():
        files = sorted(path for path in source.rglob("*") if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES)
        rng.shuffle(files)
        for path in files:
            yield path.relative_to(source).as_posix(), read_image(path, exif=True)
    else:
        with ZipFile(source) as archive:
            files = sorted(name for name in archive.namelist() if PurePosixPath(name).suffix.lower() in IMAGE_SUFFIXES)
            rng.shuffle(files)
            for name in files:
                with archive.open(name) as file:
                    yield name, read_image(file, exif=True)


def abo_photos(rng):
    # Hash-prefixed S3 paths give a stable small slice of the catalog.
    query = urlencode({"list-type": 2, "prefix": "images/original/", "max-keys": 100})
    with urlopen(f"{ABO_BUCKET}/?{query}", timeout=60) as response:
        listing = ElementTree.parse(response)
    keys = [entry.text for entry in listing.findall(".//{*}Key") if Path(entry.text).suffix.lower() in IMAGE_SUFFIXES]
    rng.shuffle(keys)
    for key in keys:
        url = f"{ABO_BUCKET}/{key}"
        with urlopen(url, timeout=60) as response:
            yield url, read_image(BytesIO(response.read()), exif=True)


def overlay(target, text, font, rng):
    layer = Image.new("L", target.size)
    ImageDraw.Draw(layer).text(
        (target.width * rng.uniform(0.32, 0.68), target.height * rng.uniform(0.22, 0.78)),
        text, font=font, anchor="mm", fill=rng.choice((70, 120, 190, 255)),
    )
    alpha = layer.rotate(rng.uniform(-25, 25), resample=Image.Resampling.BICUBIC)
    mask = alpha.point(lambda x: 255 if x else 0)
    color = Image.new("RGB", target.size, rng.choice(("white", "black", "#cbd6e3")))
    return Image.composite(color, target, alpha), target, mask, alpha


def avito(args, rng):
    font = ImageFont.truetype(args.font, size=args.size // 15)
    source = abo_photos(rng) if args.download else photos(args.source, rng)
    for source_id, photo in source:
        target = ImageOps.fit(photo, (args.size, args.size), Image.Resampling.LANCZOS)
        text = rng.choice(("ОБРАЗЕЦ", "ФОТО", "ОБЪЯВЛЕНИЕ", "ТОВАР"))
        yield source_id, *overlay(target, text, font, rng)


def smoke(args, rng):
    size = args.size
    font = ImageFont.load_default(size=size // 12)
    for i in range(args.limit or 8):
        target = Image.new("RGB", (size, size), (42, 68, 80))
        draw = ImageDraw.Draw(target)
        for _ in range(40):
            x, y = rng.randrange(size), rng.randrange(size)
            radius = rng.randint(size // 12, size // 3)
            draw.ellipse((x - radius, y - radius, x + radius, y + radius),
                         fill=tuple(rng.randrange(35, 225) for _ in range(3)))
        yield str(i), *overlay(target, "SAMPLE", font, rng)


def main():
    splits = {
        "clwd": ("test", "train"), "otr": ("OTR_hard", "OTR_easy", "train"),
        "pita": ("test", "val", "train"), "avito": ("synthetic",), "smoke": ("test",),
    }
    parser = argparse.ArgumentParser(description="Prepare aligned PNG images and a JSONL manifest.")
    parser.add_argument("dataset", choices=splits)
    parser.add_argument("--output", type=Path, required=True, help="New directory for the prepared dataset.")
    parser.add_argument("--source", type=Path, help="CLWD root, local Hugging Face Parquet, or authorized listing photos (directory or ZIP).")
    parser.add_argument("--split")
    parser.add_argument("--limit", type=int, help="Use only this many examples.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--download", action="store_true", help="Download CLWD (gdown and bsdtar), or use public ABO photos for Cyrillic synthesis.")
    parser.add_argument("--viewer", action="store_true", help="Fetch a prefix of OTR/PITA via the Hugging Face Rows API (up to 100).")
    parser.add_argument("--size", type=int, default=512, help="Image side length for smoke and Avito-style synthesis.")
    parser.add_argument("--font", default="DejaVuSans.ttf", help="Cyrillic TTF for Avito-style synthesis.")
    args = parser.parse_args()
    args.split = args.split or splits[args.dataset][0]
    if args.split not in splits[args.dataset]:
        parser.error(f"Available splits for {args.dataset}: {', '.join(splits[args.dataset])}")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.viewer:
        if args.dataset not in {"otr", "pita"} or args.source or (args.limit or 0) > 100:
            parser.error("--viewer requires otr or pita, no --source and --limit at most 100")
        args.limit = args.limit or 32
    if args.size < 64:
        parser.error("--size must be at least 64")
    if args.download and args.dataset not in {"clwd", "avito"}:
        parser.error("--download is supported for clwd and avito")
    if args.dataset == "clwd" and args.download and args.source:
        parser.error("clwd --download extracts into data/raw/CLWD; use --source for an existing extraction")
    if args.dataset == "avito":
        if bool(args.source) == args.download:
            parser.error("avito requires either --source with authorized listing photos or --download for ABO")
        if args.download:
            args.limit = args.limit or 24
    if args.output.exists():
        parser.error(f"Output directory already exists: {args.output}")
    args.output.parent.mkdir(parents=True, exist_ok=True)

    prepare = {"clwd": clwd, "otr": otr, "pita": pita, "avito": avito, "smoke": smoke}
    rows = prepare[args.dataset](args, random.Random(args.seed))
    dataset_name = "abo-ru" if args.dataset == "avito" and args.download else args.dataset
    with TemporaryDirectory(dir=args.output.parent) as temp:
        staging = Path(temp) / "prepared"
        staging.mkdir()
        for field in ("input", "target", "mask", "alpha"):
            (staging / field).mkdir()
        with closing(rows), (staging / "manifest.jsonl").open("w", encoding="utf-8") as manifest:
            count = 0
            nonempty_rows = (row for row in rows if row[3].getbbox())
            for source_id, image, target, mask, alpha in islice(nonempty_rows, args.limit):
                if any(item.size != image.size for item in (target, mask, alpha) if item is not None):
                    raise ValueError(f"{source_id}: image sizes do not match")
                sample_id = f"{dataset_name}-{args.split}-{count:06d}"
                row = dict(id=sample_id, dataset=dataset_name, split=args.split, source_id=source_id, target=None)
                for field, item in zip(("input", "target", "mask", "alpha"), (image, target, mask, alpha)):
                    if item is not None:
                        row[field] = f"{field}/{sample_id}.png"
                        item.save(staging / row[field])
                manifest.write(json.dumps(row, ensure_ascii=False) + "\n")
                count += 1
        if count == 0:
            raise ValueError(f"No examples with nonempty masks for {args.dataset}/{args.split}")
        staging.rename(args.output)
    print(f"{count} examples in {args.output / 'manifest.jsonl'}")


if __name__ == "__main__":
    main()
