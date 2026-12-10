"""One entry point for matched ready / adapted curves. Run from repository root."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys

from .artifacts import ROOT, verify_split
from .selection import validation_indices


def commands(config, output, stage):
    """Return serial commands: no training overlaps any latency measurement."""
    common = ['--size', str(config['size']), '--seed', str(config['seed']),
              '--warmup', str(config['warmup']), '--seed-mode', config['seed_mode'],
              '--warmup-mode', config['warmup_mode'], '--no-png']
    if stage == 'train':
        for model in config['models']:
            folder = output/'training'/model
            command = [sys.executable, '-m', 'src.bridges.train', '--config', config['training_configs'][model], '--output', str(folder)]
            if (folder/'latest.pt').exists():
                command.append('--resume')
            yield model, command
        return
    if stage == 'pretrained':
        for model in config['baselines']:
            yield model, [sys.executable, '-m', 'src.bridges.evaluate', '--method', model,
                          '--baseline-assets', config['baseline_assets'], '--manifest', config['test_manifest'],
                          '--output', str(output/stage/model), *common]
    for model in config['models']:
        checkpoint = (config['ready_checkpoints'][model] if stage == 'pretrained'
                      else str(output/'training'/model/'best.pt'))
        for steps in config['steps']:
            for split in ['test', 'validation']:
                name = f'{model}-nfe{steps}' + ('-validation' if split == 'validation' else '')
                manifest = config['test_manifest'] if split == 'test' else str(output/'validation.jsonl')
                yield model, [sys.executable, '-m', 'src.bridges.evaluate', '--method', 'sota',
                              '--checkpoint', checkpoint, '--steps', str(steps), '--manifest', manifest,
                              '--output', str(output/stage/name), *common]


def check_idle():
    # All cards, including cards outside CUDA_VISIBLE_DEVICES: contention matters.
    lines = subprocess.check_output(['nvidia-smi', '--query-gpu=memory.used,utilization.gpu',
                                     '--format=csv,noheader,nounits'], text=True).splitlines()
    if any(int(memory) > 1024 or int(utilization) > 5
           for memory, utilization in (line.split(',') for line in lines)):
        raise RuntimeError('GPUs are busy; no jobs were stopped. Run when GPUs are idle.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path('configs/bridge-comparison.json'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--stage', choices=['pretrained', 'train', 'finetuned', 'all'], default='all')
    parser.add_argument('--gpu', default='0')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    if Path.cwd().resolve() != ROOT:
        parser.error('Run from repository root')
    config = json.loads(args.config.read_text())
    stages = ['pretrained', 'train', 'finetuned'] if args.stage == 'all' else [args.stage]
    if args.dry_run:
        for stage in stages:
            for _, command in commands(config, args.output, stage):
                print(json.dumps(command))
        return
    for split in ['train', 'val', 'test']:
        rows = [json.loads(line) for line in Path(config[f'{split}_manifest']).read_text().splitlines()]
        verify_split(rows, split)
    configurations = [json.loads(Path(config['training_configs'][m]).read_text()) for m in config['models']]
    for field in ['updates', 'batch_size', 'seed', 'size', 'train_manifest', 'val_manifest', 'val_every', 'val_steps', 'val_limit']:
        if len({str(cfg[field]) for cfg in configurations}) != 1:
            raise ValueError(f'Unmatched training protocol: {field}')
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output/'coordinator.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = Path(config['val_manifest'])
        rows = [json.loads(line) for line in manifest.read_text().splitlines()]
        subset = [rows[i] for i in validation_indices(rows, 64, 10007)]
        for row in subset:
            for key in ['input', 'target', 'mask', 'alpha']:
                if row.get(key):
                    row[key] = os.path.relpath((manifest.parent/row[key]).resolve(), args.output.resolve())
        (args.output/'validation.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in subset))
        (args.output/'protocol.json').write_text(json.dumps(config, indent=2)+'\n')
        for stage in stages:
            for model, command in commands(config, args.output, stage):
                check_idle()
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=args.gpu)
                if model == 'brushnet':
                    env['PYTHONPATH'] = str(ROOT/'.cache/BrushNet/src')+':'+str(ROOT/'.cache/brush-deps')+':'+str(ROOT)
                print('Running', stage, model, flush=True)
                subprocess.run(command, env=env, check=True)


if __name__ == '__main__':
    main()
