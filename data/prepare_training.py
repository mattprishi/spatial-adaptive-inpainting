"""Prepare paired restoration splits, grouping by decoded clean-image hash.

CLWD training subset is selected by a stable hash of source ID (20%). OTR uses
the first 10,500 nonempty official training pairs; this subset limitation is
recorded. Test images are never used to fit or select a model.
"""
import argparse
import hashlib
import json
import os
import random
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

from PIL import Image, ImageChops
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from data.prepare import read_image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'data/prepared/phase2'

def image_hash(im):
    im = im.convert('RGB')
    return hashlib.sha256(str(im.size).encode()+im.tobytes()).hexdigest()

def hash_id(value):
    return int(hashlib.sha256(str(value).encode()).hexdigest()[:8], 16)

def without_png_metadata(raw):
    # OTR contains PNGs with very large compressed text/ICC metadata. RGB decode
    # here does not apply color management. Preserve pixel chunks/CRCs exactly.
    if not raw.startswith(b'\x89PNG\r\n\x1a\n'): return raw
    out=bytearray(raw[:8]); offset=8
    while offset<len(raw):
        length=int.from_bytes(raw[offset:offset+4],'big')
        end=offset+12+length
        if end>len(raw): raise ValueError('Truncated PNG chunk')
        if raw[offset+4:offset+8] not in {b'tEXt',b'zTXt',b'iTXt',b'iCCP'}: out.extend(raw[offset:end])
        offset=end
    return bytes(out)

def extract_clwd():
    import libarchive
    archive = ROOT/'data/raw/CLWD.rar'
    dest = ROOT/'data/raw/clwd-selected'
    if (dest/'EXTRACTED').exists(): return dest/'CLWD'
    old = json.loads((ROOT/'results/baselines.json').read_text())
    pilot = set(old['datasets']['clwd-test-24']['samples'].values())
    count = 0
    with libarchive.file_reader(str(archive)) as entries:
        for ent in entries:
            path = Path(ent.pathname)
            if '..' in path.parts or path.is_absolute(): raise ValueError(path)
            if len(path.parts) < 4 or path.parts[0] != 'CLWD': continue
            split, field = path.parts[1:3]
            if field not in {'Watermarked_image','Watermark_free_image','Mask','Alpha'}: continue
            selected = ((split == 'train' and hash_id(path.stem) % 100 < 20) or
                        (split == 'test' and (path.stem in pilot or hash_id(path.stem) % 100 < 5)))
            if not selected or not ent.isfile: continue
            p = dest/path
            p.parent.mkdir(parents=True, exist_ok=True)
            with p.open('wb') as f:
                for block in ent.get_blocks(): f.write(block)
            count += 1
    (dest/'EXTRACTED').write_text(str(count))
    return dest/'CLWD'

def clwd_rows(root, split):
    paths = sorted((root/split/'Watermarked_image').glob('*.jpg'))
    random.Random(42).shuffle(paths)
    for path in paths:
        target = root/split/'Watermark_free_image'/path.name
        mask_path = root/split/'Mask'/f'{path.stem}.png'
        with Image.open(mask_path) as f: mask = f.convert('L').point(lambda v: 255 if v else 0)
        if not mask.getbbox(): continue
        normalized = OUT/'masks'/f'clwd-{split}-{path.stem}.png'
        normalized.parent.mkdir(parents=True, exist_ok=True)
        mask.save(normalized)
        with Image.open(target) as f: digest = image_hash(f)
        row = dict(id=f'clwd-{split}-{path.stem}', source_id=path.stem,
                   dataset='clwd', official_split=split, input=str(path),
                   target=str(target), mask=str(normalized), target_sha256=digest)
        alpha = root/split/'Alpha'/f'{path.stem}.png'
        if alpha.exists(): row['alpha'] = str(alpha)
        yield row

def otr_rows(split, limit):
    folder = OUT/'otr'/split
    cache = folder/'manifest.jsonl'
    if cache.exists():
        yield from [json.loads(x) for x in cache.read_text().splitlines()]
        return
    folder.mkdir(parents=True, exist_ok=True)
    from huggingface_hub import HfApi, hf_hub_download
    from pyarrow.parquet import ParquetFile
    revision='8eaa09981b92966d4df1d283111d8b182944c602'
    files=sorted(p for p in HfApi().list_repo_files('cyberagent/OTR',repo_type='dataset',revision=revision)
                 if p.startswith(f'data/{split}-') and p.endswith('.parquet'))
    def convert(item):
        sample_id = f'otr-{split}-{item["id"]}'
        paths={key:folder/f'{sample_id}-{key}.png' for key in ['input','target','mask']}
        if all(path.exists() for path in paths.values()):
            try:
                for path in paths.values():
                    with Image.open(path) as im: im.verify()
                target=read_image(paths['target'])
                return dict(id=sample_id,source_id=str(item['id']),dataset='otr',official_split=split,
                            target_sha256=image_hash(target),**{k:str(v) for k,v in paths.items()})
            except (OSError,ValueError,SyntaxError):
                pass  # Rebuild an interrupted PNG write from the pinned source.
        source=read_image(BytesIO(without_png_metadata(item['image']['bytes'])))
        target=read_image(BytesIO(without_png_metadata(item['gt_image']['bytes'])))
        r,g,b = ImageChops.difference(source, target).split()
        mask = ImageChops.lighter(ImageChops.lighter(r,g),b).point(lambda v:255 if v else 0)
        if not mask.getbbox(): return None
        sample_id = f'otr-{split}-{item["id"]}'
        row = dict(id=sample_id, source_id=str(item['id']), dataset='otr',
                   official_split=split, target_sha256=image_hash(target))
        for field, im in [('input',source),('target',target),('mask',mask)]:
            path = folder/f'{sample_id}-{field}.png'
            temporary=path.with_suffix('.partial')
            im.save(temporary,format='PNG')
            temporary.replace(path)
            row[field] = str(path)
        return row
    rows=[]
    with ThreadPoolExecutor(max_workers=8) as pool, (folder/'progress.jsonl').open('w') as progress:
        for file in files:
            path=hf_hub_download('cyberagent/OTR',file,repo_type='dataset',revision=revision,
                                 local_dir=str(ROOT/'data/raw/otr-parquet'))
            with ParquetFile(path) as parquet:
                for batch in parquet.iter_batches(batch_size=32,columns=['id','image','gt_image']):
                    for row in pool.map(convert,batch.to_pylist()):
                        if row is not None:
                            rows.append(row)
                            progress.write(json.dumps(row)+'\n')
                        if len(rows)>=limit: break
                    if len(rows)%100<32: print('otr',split,len(rows),flush=True)
                    progress.flush()
                    if len(rows)>=limit: break
            if len(rows)>=limit: break
    temporary = cache.with_suffix('.partial')
    temporary.write_text(''.join(json.dumps(r)+'\n' for r in rows))
    temporary.replace(cache)
    yield from rows

def write_splits(rows, name):
    tests = [r for r in rows if r['official_split'] != 'train']
    test_hashes = {r['target_sha256'] for r in tests}
    train, val = [], []
    excluded = 0
    for row in rows:
        if row['official_split'] != 'train': continue
        if row['target_sha256'] in test_hashes:
            excluded += 1
            continue
        (val if hash_id(row['target_sha256']) % 100 < 5 else train).append(row)
    sets = {k:{r['target_sha256'] for r in v} for k,v in [('train',train),('val',val),('test',tests)]}
    assert not (sets['train'] & sets['val'] or sets['train'] & sets['test'] or sets['val'] & sets['test'])
    summary = {'excluded_train_test_overlap':excluded, 'grouping':'decoded RGB target sha256',
               'clwd_sampling':'20% by stable source-ID hash', 'otr_sampling':'first 10500 nonempty train pairs'}
    for split, samples in [('train',train),('val',val),('test',tests)]:
        file = OUT/f'{name}-{split}.jsonl'
        portable=[dict(row,split=split,**{key:os.path.relpath(row[key],OUT) for key in ['input','target','mask','alpha'] if row.get(key)}) for row in samples]
        data = ''.join(json.dumps(row)+'\n' for row in portable)
        if name=='mixed' and split in ['train','val']:
            from src.bridges.artifacts import verify_split
            verify_split(samples,split)
        file.write_text(data)
        summary[split] = {'count':len(samples), 'sha256':hashlib.sha256(data.encode()).hexdigest(),
                          'by_dataset':dict(Counter(r['dataset'] for r in samples))}
    (OUT/f'{name}-audit.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(summary,flush=True)

if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--clwd-only',action='store_true')
    args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    root=extract_clwd()
    rows=list(clwd_rows(root,'test'))+list(clwd_rows(root,'train'))
    write_splits(rows,'clwd')
    if not args.clwd_only:
        rows += list(otr_rows('OTR_hard',256))+list(otr_rows('OTR_easy',256))+list(otr_rows('train',10500))
        write_splits(rows,'mixed')
