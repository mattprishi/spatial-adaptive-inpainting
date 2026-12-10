"""Deterministic balanced validation selection, shared by training and evaluation."""
import numpy as np

def validation_indices(rows,limit,seed):
    groups={}
    for i,row in enumerate(rows): groups.setdefault(row.get('dataset','unknown'),[]).append(i)
    rng=np.random.default_rng(seed)
    groups={k:list(rng.permutation(v)) for k,v in sorted(groups.items())}
    selected=[]
    while len(selected)<min(limit,len(rows)):
        for values in groups.values():
            if values: selected.append(int(values.pop()))
            if len(selected)>=min(limit,len(rows)): break
    return selected

