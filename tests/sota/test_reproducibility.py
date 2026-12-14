import json
from pathlib import Path

import pytest
from src.sota.artifacts import ROOT, completed_run, evaluation_identity, verify_split
from src.sota.report import read_experiment, aggregate
from src.sota.run import commands


def test_frozen_split_detects_order_or_hash_changes(tmp_path):
    rows = [{'id':'a','target_sha256':'one'}, {'id':'b','target_sha256':'two'}]
    frozen = tmp_path/'splits.jsonl'
    frozen.write_text(''.join(json.dumps(dict(r,split='test'))+'\n' for r in rows))
    verify_split(rows, 'test', frozen)
    with pytest.raises(ValueError):
        verify_split(rows[::-1], 'test', frozen)
    with pytest.raises(ValueError):
        verify_split([dict(rows[0],target_sha256='changed'),rows[1]], 'test', frozen)


def test_reuse_detects_checkpoint_settings_and_image_changes(tmp_path):
    image = tmp_path/'image'; image.write_bytes(b'original')
    weights = tmp_path/'weights'; weights.write_bytes(b'checkpoint')
    manifest = tmp_path/'manifest.jsonl'
    manifest.write_text(json.dumps({'id':'a','input':'image'})+'\n')
    options = dict(manifest=manifest, checkpoint=weights, steps=1, method='input')
    identity = evaluation_identity(options)
    assert identity == evaluation_identity(options)
    assert identity != evaluation_identity(dict(options,steps=2))
    weights.write_bytes(b'new checkpoint')
    assert identity != evaluation_identity(options)
    weights.write_bytes(b'checkpoint'); image.write_bytes(b'changed pixels')
    assert identity != evaluation_identity(options)
    folder = tmp_path/'evaluation'
    assert not completed_run(folder, identity)
    folder.mkdir()
    with pytest.raises(ValueError,match='Incomplete'):
        completed_run(folder, identity)
    (folder/'COMPLETE').write_text(json.dumps({'identity':identity,'count':1}))
    (folder/'per_image.jsonl').write_text('{"id":"a"}\n')
    (folder/'metrics.json').write_text('{}')
    assert completed_run(folder, identity)
    with pytest.raises(ValueError,match='Cannot reuse'):
        completed_run(folder, 'different')


def test_snapshot_has_complete_symmetric_curves_and_original_measurements():
    metadata, groups = read_experiment(ROOT/'results/sota/sota_comparison')
    assert len(groups) == 53
    assert sum(map(len,groups.values())) == 4668
    for stage in ['pretrained','finetuned']:
        for model in ['lbm','i2sb']:
            for steps in [1,2,4,8,16,32]:
                assert len(groups[f'{stage}/{model}-nfe{steps}']) == 108
                assert len(groups[f'{stage}/{model}-nfe{steps}-validation']) == 64
    metrics = aggregate(groups)
    assert metrics['finetuned/i2sb-nfe1']['all']['masked_psnr_db'] == pytest.approx(22.1734909667)
    assert metrics['finetuned/lbm-nfe1']['all']['masked_psnr_db'] == pytest.approx(18.1050898286)
    assert metadata['training']['lbm']['config']['updates'] == 1000


def test_single_runner_plans_all_53_evaluations_and_two_trainings(tmp_path):
    config = json.loads((ROOT/'configs/sota/comparison.json').read_text())
    assert len(list(commands(config,tmp_path,'pretrained'))) == 29
    assert len(list(commands(config,tmp_path,'train'))) == 2
    assert len(list(commands(config,tmp_path,'finetuned'))) == 24
    for path in config['training_configs'].values():
        assert (ROOT/path).is_file()
    for stage in ['pretrained','train','finetuned']:
        for _, command in commands(config,tmp_path,stage):
            assert command[2].startswith('src.sota.')
    from data.sota.prepare_training import ROOT as preparation_root
    assert preparation_root == ROOT
