"""Derive target labels from the hash-verified source file and score sealed predictions."""
import argparse
import hashlib
import json
from pathlib import Path

import anndata
import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import confusion_matrix

from celltransfer import data
from celltransfer.metrics import donor_bootstrap, macro_f1, summary

ROOT = Path(__file__).resolve().parents[1]
COMPARISONS = [('M1_scgpt_finetune', 'B1_logistic_regression'), ('M1_scgpt_finetune', 'B3_scgpt_zero_shot'),
               ('B3_scgpt_zero_shot', 'B1_logistic_regression'), ('M1_scgpt_finetune', 'B2_knn_pca')]


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--target', type=Path, required=True, help='original CELLxGENE target h5ad')
    parser.add_argument('--sealed', type=Path, required=True)
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--protocol', type=Path, default=ROOT/'configs/protocol_v1.yaml')
    args = parser.parse_args()
    protocol = yaml.safe_load(args.protocol.read_text())
    seal = json.loads((args.sealed/'prediction_seal.json').read_text())
    if seal['status'] != 'SEALED_BEFORE_TARGET_LABELS' or sha256(args.sealed/seal['predictions']) != seal['sha256']:
        raise ValueError('prediction seal verification failed')
    if sha256(args.target) != protocol['data']['target']['sha256']:
        raise ValueError('target file hash differs from the protocol')
    with np.load(args.sealed/seal['predictions'], allow_pickle=False) as z:
        cells, classes = z['cell_id'], z['classes'].tolist()
        predictions = {m: np.asarray(classes)[z[m].argmax(1)] for m in seal['methods']}
    target = anndata.read_h5ad(args.target, backed='r')
    obs = target.obs.loc[cells]
    labels = data.map_labels(obs[protocol['data']['target']['label_column']], data.read_label_map(ROOT/protocol['labels']['map']), 'target')
    donors, tissue = obs.donor_id.astype(str).to_numpy(), obs.tissue.astype(str).to_numpy()
    out = args.output_root
    out.mkdir(parents=True, exist_ok=True)
    rows, per_donor, contrasts, result = [], [], [], {}
    for subset, in_subset in [('endometrium', tissue == 'endometrium'), ('all_tissues', np.ones(len(tissue), bool))]:
        mask = in_subset & (labels != '')
        y = labels[mask]
        result[subset] = {
            'n_cells': int(mask.sum()),
            'n_excluded_unmapped': int((in_subset & (labels == '')).sum()),
            'class_counts': pd.Series(y).value_counts().to_dict(),
        }
        for method, pred in predictions.items():
            s = summary(y, pred[mask])
            rows.append({'subset': subset, 'method': method, **{k: v for k, v in s.items() if k != 'per_class_f1'},
                         **{f'f1_{c}': f for c, f in s['per_class_f1'].items()}})
            for d in sorted(set(donors[mask])):
                m = mask & (donors == d)
                per_donor.append({
                    'subset': subset,
                    'method': method,
                    'donor': d,
                    'n_cells': int(m.sum()),
                    'macro_f1': macro_f1(labels[m], pred[m]),
                })
            if method in ('M1_scgpt_finetune', 'B1_logistic_regression', 'B3_scgpt_zero_shot'):
                matrix = confusion_matrix(y, pred[mask], labels=data.CLASSES)
                pd.DataFrame(matrix, index=data.CLASSES, columns=data.CLASSES).to_csv(out/f'confusion_{subset}_{method}.tsv', sep='\t')
        for a, b in COMPARISONS:
            boot = donor_bootstrap(y, predictions[a][mask], predictions[b][mask], donors[mask])
            contrasts.append({'subset': subset, 'candidate': a, 'baseline': b, **boot})
    pd.DataFrame(rows).to_csv(out/'summary.tsv', sep='\t', index=False)
    pd.DataFrame(per_donor).to_csv(out/'per_donor.tsv', sep='\t', index=False)
    pd.DataFrame(contrasts).to_csv(out/'contrasts.tsv', sep='\t', index=False)
    result.update(seal_sha256=seal['sha256'], superiority_rule=protocol['evaluation']['superiority_rule'],
                  primary=[c for c in contrasts if c['subset'] == 'endometrium'])
    (out/'summary.json').write_text(json.dumps(result, indent=2, default=float)+'\n')
    print(pd.DataFrame(rows)[['subset', 'method', 'macro_f1', 'balanced_accuracy', 'accuracy']].to_string(index=False))
    print(pd.DataFrame(contrasts)[['subset', 'candidate', 'baseline', 'point_estimate', 'ci_lower', 'ci_upper']].to_string(index=False))


if __name__ == '__main__':
    main()
