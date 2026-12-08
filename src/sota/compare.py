"""Paired bootstrap of masked-PSNR differences on identical evaluation IDs."""
import argparse
import json
from pathlib import Path
import numpy as np

def load(folder):
    folder=Path(folder)
    if not (folder/'COMPLETE').exists(): raise ValueError(f'Incomplete evaluation: {folder}')
    rows=[json.loads(line) for line in (folder/'per_image.jsonl').read_text().splitlines()]
    if len({r['id'] for r in rows})!=len(rows): raise ValueError('Duplicate IDs')
    return {r['id']:r for r in rows if r.get('masked_mse') is not None}

def compare(reference,candidate,repetitions=2000):
    if reference.keys()!=candidate.keys(): raise ValueError('Paired evaluation IDs differ')
    ids=sorted(reference)
    if not ids: raise ValueError('No paired examples')
    for k in ids:
        if reference[k].get('target_sha256')!=candidate[k].get('target_sha256'):
            raise ValueError(f'Target differs for {k}')
    a=np.asarray([reference[k]['masked_mse'] for k in ids])
    b=np.asarray([candidate[k]['masked_mse'] for k in ids])
    rng=np.random.default_rng(42)
    groups={}
    for i,k in enumerate(ids):
        row=reference[k]
        label=row.get('target_sha256') or row['id']
        groups.setdefault(label,[]).append(i)
    intervals=[]
    # Keep all overlays of the same clean image together; draws are paired.
    clusters=list(groups.values())
    for _ in range(repetitions):
        selection=np.concatenate([clusters[j] for j in rng.integers(0,len(clusters),size=len(clusters))])
        intervals.append(10*np.log10(max(a[selection].mean(),1e-12)/max(b[selection].mean(),1e-12)))
    return {'paired_images':len(ids),'delta_masked_psnr_db':float(10*np.log10(max(a.mean(),1e-12)/max(b.mean(),1e-12))),
            'bootstrap_95ci_db':[float(x) for x in np.percentile(intervals,[2.5,97.5])],
            'bootstrap_repetitions':repetitions,'bootstrap_unit':'clean-image cluster','clean_image_clusters':len(clusters),
            'warning':'Single inference/training seed; this CI does not include training-seed variability'}

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--reference',required=True)
    p.add_argument('--candidate',required=True); p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    result=compare(load(args.reference),load(args.candidate))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2)+'\n')
    print(result)
