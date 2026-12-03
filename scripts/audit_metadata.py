"""Metadata-only audit (M0): label vocabularies, donors, tissues, assays and count encoding.

Reads cell metadata and gene annotations; touches expression only to confirm
that stored values are raw integer counts. Run before freezing the label map.
"""
import argparse
import json
from pathlib import Path

import anndata
import numpy as np
import pandas as pd

AUTHOR_HINTS = ('author', 'cell_type_original', 'Cell type', 'celltype', 'Celltype', 'lineage', 'Lineage',
                'cell_type_fine', 'broad', 'annotation')


def audit(path, label):
    adata = anndata.read_h5ad(path, backed='r')
    obs = adata.obs
    author = [c for c in obs.columns if any(h.lower() in c.lower() for h in AUTHOR_HINTS) and c != 'cell_type']
    sample = adata.raw.X[:200] if adata.raw is not None else adata.X[:200]
    sample = sample.toarray() if hasattr(sample, 'toarray') else np.asarray(sample)
    record = {
        'label': label,
        'n_cells': int(adata.n_obs),
        'n_genes': int(adata.n_vars),
        'obs_columns': list(obs.columns),
        'var_columns': list(adata.var.columns),
        'has_raw': adata.raw is not None,
        'raw_sample_integer': bool(np.allclose(sample, np.round(sample))),
        'raw_sample_max': float(sample.max()) if sample.size else 0.0,
        'author_label_columns': author,
    }
    for column in ['donor_id', 'tissue', 'assay', 'suspension_type', 'disease', 'cell_type', 'development_stage']:
        if column in obs:
            record[column] = obs[column].astype(str).value_counts().to_dict()
    tables = {}
    if 'cell_type' in obs:
        for column in author:
            tables[column] = pd.crosstab(obs['cell_type'].astype(str), obs[column].astype(str))
    adata.file.close()
    return record, tables


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--target', type=Path, required=True)
    parser.add_argument('--output-root', type=Path, required=True)
    args = parser.parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)
    result = {}
    for label, path in [('source', args.source), ('target', args.target)]:
        record, tables = audit(path, label)
        result[label] = record
        for column, table in tables.items():
            safe = ''.join(ch if ch.isalnum() else '_' for ch in column)
            table.to_csv(args.output_root/f'{label}_celltype_vs_{safe}.tsv', sep='\t')
    (args.output_root/'metadata_audit.json').write_text(json.dumps(result, indent=2, default=str)+'\n')
    print(json.dumps({k: {x: v[x] for x in ['n_cells', 'has_raw', 'raw_sample_integer', 'author_label_columns']}
                      for k, v in result.items()}, indent=2))


if __name__ == '__main__':
    main()
