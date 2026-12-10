"""Reconstruct the original 108-example pilot, fail on any source-ID mismatch."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[2]
os.chdir(ROOT)
sys.path.insert(0,str(ROOT))
from PIL import Image
from data.prepare import read_image
from data.sota.prepare_training import image_hash

def main():
    old=json.loads((ROOT/'results/baselines.json').read_text())
    folder=ROOT/'data/prepared/pilot-restored'; folder.mkdir(parents=True,exist_ok=True)
    py=sys.executable
    (ROOT/'logs').mkdir(exist_ok=True)
    font=ROOT/'.cache/pilot-font/DejaVuSans.ttf'
    assert hashlib.sha256(font.read_bytes()).hexdigest()==old['data_versions']['abo_font_ttf_sha256']
    jobs=[('otr-hard-24',['otr','--viewer','--split','OTR_hard','--limit','24'],False),
          ('otr-easy-24',['otr','--viewer','--split','OTR_easy','--limit','24'],False),
          ('pita',['pita','--viewer','--limit','12'],False),
          ('abo-ru-dejavu',['avito','--download','--font',str(font),'--limit','24'],True)]
    def prepare(job):
        name,args,old_pillow=job
        if (folder/name/'manifest.jsonl').exists(): return
        env=dict(os.environ)
        if old_pillow: env['PYTHONPATH']=str(ROOT/'.cache/pilot-prep-pillow')+':'+str(ROOT)
        with (ROOT/f'logs/restore-pilot-{name}.log').open('a') as log:
            subprocess.run([py,'data/prepare.py',*args,'--seed','42','--output',str(folder/name)],env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
        print('PREPARED',name,flush=True)
    with ThreadPoolExecutor(max_workers=4) as pool: list(pool.map(prepare,jobs))
    # The CLWD extraction already contains every required test source ID.
    clwd=folder/'clwd-test-24'; clwd.mkdir(exist_ok=True)
    rows=[]
    for key in ['input','target','mask','alpha']: (clwd/key).mkdir(exist_ok=True)
    for old_id,source in old['datasets']['clwd-test-24']['samples'].items():
        base=ROOT/'data/raw/clwd-selected/CLWD/test'
        raw={'input':base/'Watermarked_image'/f'{source}.jpg','target':base/'Watermark_free_image'/f'{source}.jpg','mask':base/'Mask'/f'{source}.png','alpha':base/'Alpha'/f'{source}.png'}
        row=dict(id=old_id,source_id=source,dataset='clwd',split='test')
        for key,path in raw.items():
            if key=='alpha' and not path.exists(): continue
            im=read_image(path,'L' if key in ['mask','alpha'] else 'RGB')
            if key=='mask': im=im.point(lambda v:255 if v else 0)
            row[key]=f'{key}/{old_id}.png'; im.save(clwd/row[key])
        rows.append(row)
    (clwd/'manifest.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    combined=[]; audit={'protocol':'original-108','source_identity':{},'sha256':{},'files':{}}
    for name in ['otr-hard-24','otr-easy-24','clwd-test-24','abo-ru-dejavu','pita']:
        part=folder/name
        rows=[json.loads(line) for line in (part/'manifest.jsonl').read_text().splitlines()]
        expected=old['datasets'][name]['samples']
        assert {r['id']:r['source_id'] for r in rows}==expected, f'Historical source IDs changed: {name}'
        # Preserve historical order, including for the single-image warmup.
        rows=sorted(rows,key=lambda r:list(expected).index(r['id']))
        for row in rows:
            row['official_split']=row['split']
            for key in ['input','target','mask','alpha']:
                if row.get(key):
                    path=part/row[key]
                    audit['files'][row['id']+'/'+key]=hashlib.sha256(path.read_bytes()).hexdigest()
                    row[key]=str(path)
            if row.get('target'):
                with Image.open(row['target']) as im: row['target_sha256']=image_hash(im)
            combined.append(row)
        audit['source_identity'][name]=len(rows)
    reference=json.loads((ROOT/'results/sota/sota_comparison/experiment.json').read_text())['provenance']['pilot-audit']['files']
    if audit['files']!=reference:
        changed=[key for key in set(audit['files'])|set(reference) if audit['files'].get(key)!=reference.get(key)]
        raise ValueError(f'Reconstructed test files differ from recorded comparison: {changed[:10]}')
    historical_order=[r['id'] for r in old['runs']['lama']['timings']]
    assert [r['id'] for r in combined]==historical_order
    assert len(combined)==108
    training=[json.loads(line) for line in (ROOT/'data/prepared/phase2/mixed-train.jsonl').read_text().splitlines()]
    validation=[json.loads(line) for line in (ROOT/'data/prepared/phase2/mixed-val.jsonl').read_text().splitlines()]
    test_hashes={r['target_sha256'] for r in combined if r.get('target_sha256')}
    assert not test_hashes & {r['target_sha256'] for r in training+validation}, 'Legacy target overlaps training/validation'
    from src.sota.artifacts import verify_split
    verify_split(combined,'test')
    for row in combined:
        for key in ['input','target','mask','alpha']:
            if row.get(key): row[key]=os.path.relpath(row[key],folder)
    manifest=folder/'benchmark.jsonl'; manifest.write_text(''.join(json.dumps(r)+'\n' for r in combined))
    audit['sha256']['manifest']=hashlib.sha256(manifest.read_bytes()).hexdigest()
    audit['historical_pixel_identity']='Historical PNG hashes unavailable; source IDs and recipes checked, input-metric verification recorded separately.'
    (folder/'audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    print('PILOT_RESTORED',len(combined),audit['sha256']['manifest'],flush=True)

if __name__=='__main__': main()
