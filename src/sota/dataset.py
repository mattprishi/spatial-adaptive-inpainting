import json
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

class Pairs(Dataset):
    def __init__(self,manifest,size=512):
        self.manifest=Path(manifest)
        self.rows=[json.loads(line) for line in self.manifest.read_text().splitlines() if line.strip()]
        if not self.rows or any(not r.get('target') for r in self.rows):
            raise ValueError('Training/validation requires nonempty paired data')
        self.size=size

    def __len__(self): return len(self.rows)

    def __getitem__(self,index):
        row=self.rows[index]
        images={}
        original=None
        for key in ['input','target','mask']:
            with Image.open(self.manifest.parent/row[key]) as file:
                im=file.convert('L' if key=='mask' else 'RGB')
            if original is None: original=im.size
            if original!=im.size: raise ValueError(f'Unaligned sample {row["id"]}')
            scale=self.size/max(im.size)
            width,height=[max(1,round(v*scale)) for v in im.size]
            im=im.resize((width,height),Image.Resampling.NEAREST if key=='mask' else Image.Resampling.LANCZOS)
            arr=np.array(im)
            pad=((0,self.size-height),(0,self.size-width))
            if key=='mask':
                arr=np.pad(arr,pad,mode='constant')
                tensor=torch.from_numpy(arr.copy()).unsqueeze(0).float().ge(128).float()
            else:
                arr=np.pad(arr,(*pad,(0,0)),mode='edge')
                tensor=torch.from_numpy(arr.copy()).permute(2,0,1).float()/127.5-1
            images[key]=tensor
        valid=torch.zeros(1,self.size,self.size)
        valid[:,:height,:width]=1
        return dict(images,valid=valid,id=row['id'])
