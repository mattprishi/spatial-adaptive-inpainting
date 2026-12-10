"""Optional CPU integration check against pinned vendor and downloaded weights."""
import ast
from pathlib import Path

import pytest
from src.bridges.artifacts import ROOT


def test_lbm_constructor_matches_upstream_and_checkpoint_shapes():
    upstream = ROOT/'vendor/LBM/examples/training/train_lbm_surface.py'
    checkpoint = ROOT/'weights/lbm-relighting/model.safetensors'
    if not upstream.exists() or not checkpoint.exists():
        pytest.skip('Requires pinned vendor/LBM and official checkpoint; no GPU needed')
    torch = pytest.importorskip('torch')
    from safetensors import safe_open
    import sys
    sys.path.insert(0,str(ROOT/'vendor/LBM/src'))
    from lbm.models.unets import DiffusersUNet2DCondWrapper

    def kwargs(path):
        call = next(n for n in ast.walk(ast.parse(path.read_text()))
                    if isinstance(n,ast.Call) and isinstance(n.func,ast.Name)
                    and n.func.id == 'DiffusersUNet2DCondWrapper')
        variables = {'unet_input_channels':4,'vae_num_channels':4}
        return {arg.arg:(variables[arg.value.id] if isinstance(arg.value,ast.Name)
                        else ast.literal_eval(arg.value)) for arg in call.keywords}
    settings = kwargs(ROOT/'src/bridges/lbm_factory.py')
    assert settings == kwargs(upstream)
    with torch.device('meta'):
        model = DiffusersUNet2DCondWrapper(**settings)
    actual = {name:tuple(tensor.shape) for name,tensor in model.state_dict().items()}
    with safe_open(checkpoint,framework='pt',device='cpu') as weights:
        expected = {key.removeprefix('denoiser.'):tuple(weights.get_slice(key).get_shape())
                    for key in weights.keys() if key.startswith('denoiser.')}
    assert actual == expected
    assert sum(p.numel() for p in model.parameters()) == 2426231044
