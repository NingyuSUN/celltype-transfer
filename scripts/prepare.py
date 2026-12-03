"""Prepare training, validation and (label-free) target inputs for every method."""
import argparse
import hashlib
import json
from pathlib import Path

import anndata
import numpy as np
import pandas as pd
import yaml

from celltransfer import data

ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def subset(counts, gene_index, cells, obs, var):
    return anndata.AnnData(X=counts[cells][:, gene_index].astype(np.float32), obs=obs.iloc[cells].reset_index(drop=True),
                           var=var)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--target', type=Path, required=True)
    parser.add_argument('--vocab', type=Path, required=True, help='scGPT whole-human vocab.json')
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--protocol', type=Path, default=ROOT/'configs/protocol_v1.yaml')
    args = parser.parse_args()
    protocol = yaml.safe_load(args.protocol.read_text())
    for name, path in [('source', args.source), ('target', args.target)]:
        if sha256(path) != protocol['data'][name]['sha256']:
            raise ValueError(f'{name} file hash differs from the protocol')
    out = args.output_root
    if (out/'prepare_receipt.json').exists():
        raise ValueError('prepared outputs already exist')
    out.mkdir(parents=True, exist_ok=True)
    label_map = data.read_label_map(ROOT/protocol['labels']['map'])
    seed = protocol['splits']['seed']
    source, target = anndata.read_h5ad(args.source), anndata.read_h5ad(args.target)
    s_counts, s_genes, s_var = data.raw_counts(source)
    t_counts, t_genes, _ = data.raw_counts(target)
    s_library = np.asarray(s_counts.sum(axis=1)).ravel()
    t_library = np.asarray(t_counts.sum(axis=1)).ravel()
    s_classes = data.map_labels(source.obs[protocol['data']['source']['label_column']], label_map, 'source')
    donors_s, donors_t = set(source.obs.donor_id.astype(str)), set(target.obs.donor_id.astype(str))
    if donors_s & donors_t:
        raise ValueError('source and target donors overlap')

    vocab = json.loads(args.vocab.read_text())
    symbols = s_var['feature_name'].astype(str).to_numpy()
    common = np.isin(s_genes, t_genes) & np.isin(symbols, list(vocab)) & ~pd.Series(symbols).duplicated(keep=False).to_numpy()
    s_index = np.flatnonzero(common)
    t_position = pd.Series(np.arange(len(t_genes)), index=t_genes)

    val_donors = data.validation_donors(source.obs.donor_id.astype(str), n=protocol['splits']['n_validation_donors'], seed=seed)
    mapped = s_classes != ''
    valid_s = mapped & (s_library > 0)
    in_val = source.obs.donor_id.astype(str).isin(val_donors).to_numpy()
    train_pool = np.flatnonzero(valid_s & ~in_val)
    if len(train_pool) == 0:
        raise ValueError('no training cells with positive library size')
    train_cells = train_pool[data.capped_subsample(s_classes[train_pool], cap=protocol['training_cells']['per_class_cap'], seed=seed)]
    val_cells = np.flatnonzero(valid_s & in_val)
    target_cells = np.flatnonzero(t_library > 0)
    if len(train_cells) == 0 or len(val_cells) == 0 or len(target_cells) == 0:
        raise ValueError('empty split after filtering non-positive library sizes')

    hvg_local = data.select_hvgs(s_counts[train_cells][:, s_index], s_library[train_cells], n_top=protocol['features']['n_hvg'])
    hvg_s = s_index[hvg_local]
    hvg_t = t_position.loc[s_genes[hvg_s]].to_numpy()
    s_hvg_library = np.asarray(s_counts[:, hvg_s].sum(axis=1)).ravel()
    t_hvg_library = np.asarray(t_counts[:, hvg_t].sum(axis=1)).ravel()
    zero_hvg_filtered = {
        'train': int((s_hvg_library[train_cells] <= 0).sum()),
        'validation': int((s_hvg_library[val_cells] <= 0).sum()),
        'target': int((t_hvg_library[target_cells] <= 0).sum()),
    }
    train_cells = train_cells[s_hvg_library[train_cells] > 0]
    val_cells = val_cells[s_hvg_library[val_cells] > 0]
    target_cells = target_cells[t_hvg_library[target_cells] > 0]
    if len(train_cells) == 0 or len(val_cells) == 0 or len(target_cells) == 0:
        raise ValueError('empty split after filtering cells with zero counts across selected HVGs')

    var = pd.DataFrame({
        'gene_id': s_genes[hvg_s],
        'feature_name': symbols[hvg_s],
        'id_in_vocab': [vocab[s] for s in symbols[hvg_s]],
    })
    var.index = var.gene_id.to_numpy()
    s_obs = pd.DataFrame({
        'cell_id': source.obs_names.to_numpy(),
        'donor_id': source.obs.donor_id.astype(str).to_numpy(),
        'tissue': source.obs.tissue.astype(str).to_numpy(),
        'cell_class': s_classes,
        'library': s_library,
        'hvg_library': s_hvg_library,
    })
    t_obs = pd.DataFrame({
        'cell_id': target.obs_names.to_numpy(),
        'donor_id': target.obs.donor_id.astype(str).to_numpy(),
        'tissue': target.obs.tissue.astype(str).to_numpy(),
        'library': t_library,
        'hvg_library': t_hvg_library,
    })
    for name, frame in [('train', subset(s_counts, hvg_s, train_cells, s_obs, var)),
                        ('validation', subset(s_counts, hvg_s, val_cells, s_obs, var)),
                        ('target', subset(t_counts, hvg_t, target_cells, t_obs, var))]:
        frame.obs.index = frame.obs.cell_id.to_numpy()
        frame.write_h5ad(out/f'{name}.h5ad')
    receipt = {
        'status': 'PREPARED_TARGET_LABEL_FREE',
        'target_labels_written': False,
        'validation_donors': val_donors,
        'training_donors': sorted(donors_s - set(val_donors)),
        'target_donors': sorted(donors_t),
        'n_train': len(train_cells),
        'n_validation': len(val_cells),
        'n_target': len(target_cells),
        'n_source_excluded': int((~mapped).sum()),
        'n_zero_library_filtered': {
            'source': int((mapped & (s_library <= 0)).sum()),
            'target': int((t_library <= 0).sum()),
        },
        'n_zero_hvg_filtered': zero_hvg_filtered,
        'train_class_counts': pd.Series(s_classes[train_cells]).value_counts().to_dict(),
        'validation_class_counts': pd.Series(s_classes[val_cells]).value_counts().to_dict(),
        'candidate_genes': int(common.sum()),
        'hvgs': len(hvg_s),
        'inputs': {'source': sha256(args.source), 'target': sha256(args.target), 'vocab': sha256(args.vocab)},
        'outputs': {p.name: sha256(p) for p in sorted(out.glob('*.h5ad'))},
    }
    (out/'prepare_receipt.json').write_text(json.dumps(receipt, indent=2)+'\n')
    print(json.dumps({k: receipt[k] for k in ['validation_donors', 'n_train', 'n_validation', 'n_target', 'hvgs']}))


if __name__ == '__main__':
    main()
