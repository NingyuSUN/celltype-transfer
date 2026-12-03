"""Synthetic end-to-end engineering run: prepare -> methods -> seal -> evaluate.

Set SCGPT_MODEL_DIR to the official whole-human checkpoint folder to include the
scGPT zero-shot and one-epoch fine-tuning steps (CPU). Synthetic data checks
plumbing and leakage boundaries only, never model quality.
"""
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import anndata
import numpy as np
import pandas as pd
import pytest
import yaml
from scipy import sparse

from celltransfer import data

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = os.environ.get('SCGPT_MODEL_DIR')
SOURCE_LABELS = {'stromal_fibroblast': 'dS', 'perivascular': 'PV MYH11', 'uterine_smooth_muscle': 'uSMC',
                 'endothelial': 'Endothelial ACKR1', 'epithelial': 'Lumenal', 'ciliated': 'Ciliated',
                 'lymphoid': 'Lymphoid', 'myeloid': 'Myeloid'}
TARGET_LABELS = {'stromal_fibroblast': 'dS2', 'perivascular': 'PV-STEAP4', 'uterine_smooth_muscle': 'uSMC',
                 'endothelial': 'PCV', 'epithelial': 'Lumenal', 'ciliated': 'Ciliated', 'lymphoid': 'NK-cells',
                 'myeloid': 'Macrophage'}


def symbols(n):
    if MODEL_DIR:
        vocab = json.loads((Path(MODEL_DIR)/'vocab.json').read_text())
        return [g for g in vocab if not g.startswith('<')][:n], vocab
    names = [f'GENE{i}' for i in range(n)]
    return names, {g: i for i, g in enumerate(names)}


def make(path, labels, excluded, donors, tissues, genes, rng, label_column):
    rows, blocks = [], []
    for d_i, donor in enumerate(donors):
        for k, cls in enumerate([*data.CLASSES, 'excluded']):
            n = 6
            rate = np.full(len(genes), 0.3)
            if cls != 'excluded':
                rate[k*12:(k+1)*12] = 6.0
            blocks.append(rng.poisson(rate, size=(n, len(genes))))
            label = labels[cls] if cls != 'excluded' else excluded
            rows += [{'donor_id': donor, 'tissue': tissues[(d_i+i) % len(tissues)], label_column: label}
                     for i in range(n)]
    counts = sparse.csr_matrix(np.vstack(blocks).astype(np.float32))
    obs = pd.DataFrame(rows)
    obs.index = [f'{path.stem}_{i}' for i in range(len(obs))]
    var = pd.DataFrame({'feature_name': genes}, index=[f'ENSG{i:011d}' for i in range(len(genes))])
    adata = anndata.AnnData(X=counts.copy(), obs=obs, var=var)
    adata.raw = adata.copy()
    adata.write_h5ad(path)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run(*args):
    env = {**os.environ, 'PYTHONPATH': str(ROOT/'src')}
    subprocess.run([sys.executable, *map(str, args)], cwd=ROOT, env=env, check=True)


def _setup_fixture(tmp_path):
    rng = np.random.default_rng(0)
    genes, vocab = symbols(120)
    source, target = tmp_path/'source.h5ad', tmp_path/'target.h5ad'
    make(source, SOURCE_LABELS, 'Other', [f'S{i}' for i in range(15)], ['endometrium'], genes, rng, 'Cell type')
    make(target, TARGET_LABELS, 'Immune', [f'T{i}' for i in range(5)], ['endometrium', 'myometrium'], genes, rng,
         'author_cell_type')
    vocab_path = tmp_path/'vocab.json'
    vocab_path.write_text(json.dumps(vocab))
    protocol = yaml.safe_load((ROOT/'configs/protocol_v1.yaml').read_text())
    protocol['data']['source']['sha256'], protocol['data']['target']['sha256'] = sha256(source), sha256(target)
    protocol['features']['n_hvg'], protocol['training_cells']['per_class_cap'] = 100, 30
    protocol_path = tmp_path/'protocol.yaml'
    protocol_path.write_text(yaml.safe_dump(protocol))
    return source, target, vocab_path, protocol, protocol_path


def test_prepare_and_simple_baselines(tmp_path):
    source, target, vocab_path, _, protocol_path = _setup_fixture(tmp_path)
    prepared, results = tmp_path/'prepared', tmp_path/'runs'
    run('scripts/prepare.py', '--source', source, '--target', target, '--vocab', vocab_path, '--output-root', prepared,
        '--protocol', protocol_path)
    receipt = json.loads((prepared/'prepare_receipt.json').read_text())
    assert receipt['target_labels_written'] is False and len(receipt['validation_donors']) == 3
    target_prepared = anndata.read_h5ad(prepared/'target.h5ad')
    assert 'cell_class' not in target_prepared.obs
    assert 'hvg_library' in target_prepared.obs
    run('scripts/run_methods.py', 'simple', '--prepared', prepared, '--output-root', results, '--protocol', protocol_path)
    with np.load(results/'predictions/simple.npz', allow_pickle=False) as z:
        assert z['B1_logistic_regression'].shape == (target_prepared.n_obs, len(data.CLASSES))
        assert z['B2_knn_pca'].shape == (target_prepared.n_obs, len(data.CLASSES))


@pytest.mark.skipif(not MODEL_DIR, reason='SCGPT_MODEL_DIR not set; scGPT checkpoint steps skipped')
def test_end_to_end_with_scgpt(tmp_path):
    source, target, vocab_path, protocol, protocol_path = _setup_fixture(tmp_path)
    prepared, results = tmp_path/'prepared', tmp_path/'runs'
    run('scripts/prepare.py', '--source', source, '--target', target, '--vocab', vocab_path, '--output-root', prepared,
        '--protocol', protocol_path)
    run('scripts/run_methods.py', 'simple', '--prepared', prepared, '--output-root', results, '--protocol', protocol_path)
    common = ['--prepared', prepared, '--output-root', results, '--model-dir', MODEL_DIR, '--device', 'cpu',
              '--protocol', protocol_path]
    run('scripts/run_methods.py', 'zero_shot', *common)
    for seed in protocol['methods']['M1_scgpt_finetune']['seeds']:
        run('scripts/run_methods.py', 'finetune', '--seed', seed, '--epochs', 1, *common)
    refit = tmp_path/'refit'
    run('scripts/run_methods.py', 'zero_shot_refit', '--prepared', prepared, '--embeddings',
        results/'predictions/zero_shot_embeddings.npz', '--output-root', refit, '--protocol', protocol_path)
    assert json.loads((refit/'predictions/zero_shot.json').read_text())['info']['candidates'] == \
        protocol['methods']['B3_scgpt_zero_shot']['C_candidates']
    run('scripts/seal.py', '--prediction-root', refit/'predictions', '--prediction-root', results/'predictions',
        '--output-root', tmp_path/'sealed', '--allow-smoke', '--protocol', protocol_path)
    run('scripts/evaluate.py', '--target', target, '--sealed', tmp_path/'sealed', '--output-root', tmp_path/'report',
        '--protocol', protocol_path)
    table = pd.read_csv(tmp_path/'report/summary.tsv', sep='\t')
    assert set(table.method) >= {'B1_logistic_regression', 'B3_scgpt_zero_shot', 'M1_scgpt_finetune'}
    assert table.loc[table.method.eq('B1_logistic_regression'), 'macro_f1'].min() > 0.9
