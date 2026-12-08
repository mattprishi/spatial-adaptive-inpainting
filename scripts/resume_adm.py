"""Resume the official ADM download with bounded parallel ranges and verify MD5."""
import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import shutil
import time
import urllib.request

ROOT=Path(__file__).resolve().parents[1]
url='https://openaipublic.blob.core.windows.net/diffusion/jul-2021/256x256_diffusion_uncond.pt'
p=ROOT/'weights/adm/256x256_diffusion_uncond.pt'
partial=Path(str(p)+'.partial')
if p.exists(): raise SystemExit('Already downloaded')
with urllib.request.urlopen(urllib.request.Request(url,method='HEAD'),timeout=60) as r:
    total=int(r.headers['Content-Length']); expected=r.headers['Content-MD5']
prefix=partial.stat().st_size if partial.exists() else 0
parts=p.parent/'download-ranges'; parts.mkdir(exist_ok=True)
chunk=32*1024*1024
def fetch(start):
    end=min(total,start+chunk)-1
    target=parts/f'{start}-{end}'
    if target.exists() and target.stat().st_size==end-start+1: return target
    for attempt in range(4):
        try:
            req=urllib.request.Request(url,headers={'Range':f'bytes={start}-{end}'})
            with urllib.request.urlopen(req,timeout=120) as r:
                assert r.status==206 and r.headers['Content-Range'].startswith(f'bytes {start}-{end}/')
                data=r.read()
            assert len(data)==end-start+1
            target.write_bytes(data)
            return target
        except Exception:
            if attempt==3: raise
            time.sleep(2**attempt)
starts=list(range(prefix,total,chunk))
with ThreadPoolExecutor(max_workers=8) as pool:
    futures=[pool.submit(fetch,s) for s in starts]
    for i,f in enumerate(as_completed(futures)):
        f.result(); print('completed',i+1,'/',len(starts),flush=True)
assembled=Path(str(p)+'.assembled')
with assembled.open('wb') as out:
    if prefix:
        with partial.open('rb') as f: shutil.copyfileobj(f,out)
    for start in starts:
        end=min(total,start+chunk)-1
        with (parts/f'{start}-{end}').open('rb') as f: shutil.copyfileobj(f,out)
assert assembled.stat().st_size==total
with assembled.open('rb') as f: digest=hashlib.file_digest(f,'md5').digest()
assert base64.b64encode(digest).decode()==expected,'Official server checksum mismatch'
assembled.replace(p)
result=json.loads((ROOT/'results/assets.json').read_text())
result['adm']={'url':url,'bytes':total,'md5':digest.hex()}
(ROOT/'results/assets.json').write_text(json.dumps(result,indent=2)+'\n')
partial.unlink(missing_ok=True)
for path in parts.iterdir(): path.unlink()
parts.rmdir()
print('ADM_DOWNLOAD_VERIFIED',flush=True)
