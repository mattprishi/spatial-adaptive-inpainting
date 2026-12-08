"""Download only Diffusers components of the official model after user-authorized HF access."""
import json
from pathlib import Path
from huggingface_hub import snapshot_download
ROOT=Path(__file__).resolve().parents[1]
repo='black-forest-labs/FLUX.1-Fill-dev'; revision='7326a96224b2513681b5d97281c83af967926bb6'
path=ROOT/'weights/flux-fill'
snapshot_download(repo,revision=revision,local_dir=path,
                  allow_patterns=['model_index.json','scheduler/*','text_encoder/*','text_encoder_2/*',
                                  'tokenizer/*','tokenizer_2/*','transformer/*','vae/*'],max_workers=4)
(ROOT/'results/flux-assets.json').write_text(json.dumps({'repo':repo,'revision':revision,'path':str(path),'complete':True},indent=2)+'\n')
print('FLUX_ASSETS_COMPLETE')
