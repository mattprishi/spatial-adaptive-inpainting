"""Collect a completed repeat into the same compact report format."""
import argparse
import json
from pathlib import Path

from .artifacts import ROOT, file_sha256
from .run import commands


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    root = args.runs_root
    protocol = json.loads((root/'protocol.json').read_text())
    if args.output.exists():
        parser.error('Use a new snapshot output directory')
    metadata = {'schema_version':1, 'protocol':protocol, 'runs':{}, 'model_configs':{}, 'training':{}, 'checkpoints':{}}
    records = []
    for stage in ['pretrained','finetuned']:
        for _, command in commands(protocol, root, stage):
            folder = Path(command[command.index('--output')+1])
            done = json.loads((folder/'COMPLETE').read_text())
            rows = [json.loads(line) for line in (folder/'per_image.jsonl').read_text().splitlines()]
            if done['count'] != len(rows):
                raise ValueError(f'Incomplete run: {folder}')
            name = f'{stage}/{folder.name}'
            run = json.loads((folder/'run.json').read_text())
            config = run.pop('model_config')
            reference = f'{stage}/{folder.name.split("-nfe")[0]}'
            metadata['model_configs'][reference] = config
            run['model_config_ref'] = reference
            run['identity'] = done['identity']
            metadata['runs'][name] = run
            records.extend(dict(row,run=name) for row in rows)
    for model in protocol['models']:
        folder = root/'training'/model
        config = json.loads((folder/'config.json').read_text())
        completion = json.loads((folder/'TRAINING_COMPLETE.json').read_text())
        events = [json.loads(line) for line in (folder/'train.jsonl').read_text().splitlines()]
        if [row['step'] for row in events] != list(range(1,config['updates']+1)):
            raise ValueError(f'Training log has missing or repeated updates: {model}')
        validation = [json.loads(line) for line in (folder/'validation.jsonl').read_text().splitlines()]
        ids = validation[0]['sample_ids']
        if any(row.pop('sample_ids') != ids for row in validation):
            raise ValueError('Validation selection changed during training')
        summary = json.loads((folder/'model-summary.json').read_text())
        metadata['training'][model] = dict(config=config,completion=completion,
            trainable_parameters=summary['trainable_parameters'], update_seconds=sum(row['seconds'] for row in events),
            peak_allocated_gb=max(row['peak_allocated_gb'] for row in events), validation_ids=ids,validation=validation)
        for path in [folder/'best.pt', Path(protocol['ready_checkpoints'][model])]:
            metadata['checkpoints'][str(path)] = {'sha256':file_sha256(path),'bytes':path.stat().st_size}
    # Keep snapshots portable; original file hashes still describe the source files.
    def portable(value):
        if isinstance(value,dict): return {str(k).replace(str(ROOT)+'/', ''):portable(v) for k,v in value.items()}
        if isinstance(value,list): return [portable(v) for v in value]
        if isinstance(value,str): return value.replace(str(ROOT)+'/', '')
        return value
    args.output.mkdir(parents=True)
    (args.output/'experiment.json').write_text(json.dumps(portable(metadata),indent=2)+'\n')
    (args.output/'measurements.jsonl').write_text(''.join(json.dumps(row,separators=(',',':'))+'\n' for row in records))
    print('Collected',len(metadata['runs']),'evaluations')


if __name__ == '__main__':
    main()
