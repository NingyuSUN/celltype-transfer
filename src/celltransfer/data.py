"""Source/target preparation: label mapping, donor split, subsample, training-only HVGs.

Target outputs carry expression, donor and tissue only. Target labels are derived
again from the hash-verified source file at evaluation time, after predictions
are sealed.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse

CLASSES = ['stromal_fibroblast', 'perivascular', 'uterine_smooth_muscle', 'endothelial', 'epithelial',
           'ciliated', 'lymphoid', 'myeloid']


def read_label_map(path):
    table = pd.read_csv(path, sep='\t', keep_default_na=False)
    if table.duplicated(['dataset', 'author_label']).any():
        raise ValueError('duplicate author labels in the label map')
    if not set(table.coarse_class) <= set(CLASSES) | {'EXCLUDE'}:
        raise ValueError('label map uses an undeclared class')
    return table


def map_labels(author_labels, label_map, dataset):
    """Coarse class per cell; EXCLUDE becomes '' ; an unmapped author label is an error."""
    rows = label_map[label_map.dataset.eq(dataset)]
    lookup = dict(zip(rows.author_label, rows.coarse_class))
    labels = pd.Series(author_labels, dtype=str)
    unknown = sorted(set(labels) - set(lookup))
    if unknown:
        raise ValueError(f'{dataset}: unmapped author labels {unknown}')
    return labels.map(lookup).replace('EXCLUDE', '').to_numpy()


def raw_counts(adata):
    """Raw integer counts with gene IDs from adata.raw (CELLxGENE schema)."""
    if adata.raw is None:
        raise ValueError('expected raw counts in adata.raw')
    counts = sparse.csr_matrix(adata.raw.X)
    sample = counts.data[:100000]
    if sample.size and not np.allclose(sample, np.round(sample)):
        raise ValueError('raw.X is not integer counts')
    return counts, adata.raw.var_names.to_numpy(), adata.raw.var


def validation_donors(donors, n=3, seed=2026):
    ordered = sorted(set(donors))
    return sorted(np.random.default_rng(seed).choice(ordered, size=n, replace=False).tolist())


def capped_subsample(classes, cap=4000, seed=2026):
    """Indices with at most ``cap`` cells per class, sorted, seeded."""
    rng = np.random.default_rng(seed)
    keep = []
    for name in CLASSES:
        index = np.flatnonzero(np.asarray(classes) == name)
        keep.append(index if len(index) <= cap else rng.choice(index, size=cap, replace=False))
    return np.sort(np.concatenate(keep))


def log_cp10k(counts, library):
    """log1p(count / library * 1e4) with libraries over all measured genes."""
    library = np.asarray(library, dtype=np.float64)
    if (library <= 0).any():
        raise ValueError('libraries must be positive')
    return (sparse.diags(1e4/library) @ sparse.csr_matrix(counts, dtype=np.float64)).log1p().tocsr()


def select_hvgs(counts, library, n_top=3000):
    """scanpy seurat-flavour HVGs on log1p CP10k of the supplied (training) cells."""
    import anndata
    import scanpy as sc
    adata = anndata.AnnData(X=log_cp10k(counts, library).astype(np.float32))
    sc.pp.highly_variable_genes(adata, flavor='seurat', n_top_genes=n_top)
    chosen = np.flatnonzero(adata.var.highly_variable.to_numpy())
    if len(chosen) != n_top:
        raise ValueError(f'expected {n_top} HVGs, got {len(chosen)}')
    return chosen
