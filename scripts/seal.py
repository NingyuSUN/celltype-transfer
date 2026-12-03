"""Average fine-tuning seeds and seal every target prediction archive before evaluation."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _find(roots, name):
    return next(r/name for r in roots if (r/name).exists())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prediction-root', type=Path, action='append', required=True)
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--allow-smoke', action='store_true')
    parser.add_argument('--protocol', type=Path, default=ROOT/'configs/protocol_v1.yaml')
    args = parser.parse_args()
    protocol = yaml.safe_load(args.protocol.read_text())
    seeds = protocol['methods']['M1_scgpt_finetune']['seeds']
    records, arrays = {}, {}
    for name in ['simple', 'zero_shot', *[f'finetune_s{s}' for s in seeds]]:
        record = json.loads(_find(args.prediction_root, f'{name}.json').read_text())
        if record['engineering_smoke'] and not args.allow_smoke:
            raise ValueError(f'{name} is an engineering smoke run')
        if record['target_labels_loaded'] is not False:
            raise ValueError(f'{name} does not certify target-label blindness')
        with np.load(_find(args.prediction_root, f'{name}.npz'), allow_pickle=False) as z:
            arrays[name] = {k: z[k] for k in z.files}
        records[name] = record
    cells = arrays['simple']['cell_id']
    for name, value in arrays.items():
        if not np.array_equal(value['cell_id'], cells):
            raise ValueError(f'{name}: target cell order differs')
    final = {k: v for k, v in arrays['simple'].items() if k not in ('cell_id', 'classes')}
    final['B3_scgpt_zero_shot'] = arrays['zero_shot']['B3_scgpt_zero_shot']
    for s in seeds:
        final[f'M1_scgpt_finetune_s{s}'] = arrays[f'finetune_s{s}']['M1_scgpt_finetune']
    final['M1_scgpt_finetune'] = np.mean([final[f'M1_scgpt_finetune_s{s}'] for s in seeds], axis=0)
    args.output_root.mkdir(parents=True, exist_ok=True)
    archive = args.output_root/'target_predictions.npz'
    if archive.exists():
        raise ValueError('sealed predictions already exist')
    np.savez_compressed(archive, cell_id=cells, classes=arrays['simple']['classes'], **final)
    seal = {
        'status': 'SEALED_BEFORE_TARGET_LABELS',
        'target_labels_loaded': False,
        'predictions': archive.name,
        'sha256': sha256(archive),
        'methods': sorted(final),
        'engineering_smoke': any(r['engineering_smoke'] for r in records.values()),
        'runs': {k: {x: v[x] for x in ['seconds', 'info', 'seed'] if x in v} for k, v in records.items()},
    }
    (args.output_root/'prediction_seal.json').write_text(json.dumps(seal, indent=2, default=float)+'\n')
    print(json.dumps({'sha256': seal['sha256'], 'methods': seal['methods']}))


if __name__ == '__main__':
    main()
