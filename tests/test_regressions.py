"""Regression tests for data QC guards, normalization, scGPT Collator determinism, Kaggle staging, and audit."""
import ast
import hashlib
import importlib.util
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

from celltransfer import baselines, data

ROOT = Path(__file__).resolve().parents[1]
SOURCE_LABELS = {'stromal_fibroblast': 'dS', 'perivascular': 'PV MYH11', 'uterine_smooth_muscle': 'uSMC',
                 'endothelial': 'Endothelial ACKR1', 'epithelial': 'Lumenal', 'ciliated': 'Ciliated',
                 'lymphoid': 'Lymphoid', 'myeloid': 'Myeloid'}
TARGET_LABELS = {'stromal_fibroblast': 'dS2', 'perivascular': 'PV-STEAP4', 'uterine_smooth_muscle': 'uSMC',
                 'endothelial': 'PCV', 'epithelial': 'Lumenal', 'ciliated': 'Ciliated', 'lymphoid': 'NK-cells',
                 'myeloid': 'Macrophage'}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _run(*args):
    env = {**os.environ, 'PYTHONPATH': str(ROOT / 'src')}
    return subprocess.run([sys.executable, *map(str, args)], cwd=ROOT, env=env, check=False,
                          text=True, capture_output=True)


def test_prepare_filters_zero_library_and_zero_hvg_cells(tmp_path):
    """prepare.py must filter cells with library <= 0 or HVG row-sum == 0 across all splits."""
    rng = np.random.default_rng(7)
    # 60 genes in vocab (eligible for 40 HVGs) + 20 non-vocab genes so a cell can have
    # positive total library yet zero counts across all candidate/selected HVGs.
    vocab_genes = [f'VGENE{i}' for i in range(60)]
    extra_genes = [f'EXTRA{i}' for i in range(20)]
    all_genes = vocab_genes + extra_genes
    vocab = {g: i for i, g in enumerate(vocab_genes)}

    def build_h5ad(path, labels, donors, label_col):
        rows, blocks = [], []
        for donor in donors:
            for k, cls in enumerate(data.CLASSES):
                rate = np.full(len(all_genes), 0.4)
                rate[(k * 5) % 50:((k * 5) % 50) + 5] = 8.0
                mat = rng.poisson(rate, size=(4, len(all_genes)))
                blocks.append(mat)
                rows += [{'donor_id': donor, 'tissue': 'endometrium', label_col: labels[cls]} for _ in range(4)]
        mat = np.vstack(blocks).astype(np.float32)
        # Inject one all-zero cell (library == 0) and one cell with counts ONLY in non-vocab genes (HVG sum == 0)
        # in the first donor and last donor so both train/val and target splits exercise the guards.
        mat[0, :] = 0.0
        mat[1, :60] = 0.0
        mat[1, 60:] = 5.0
        mat[-2, :] = 0.0
        mat[-1, :60] = 0.0
        mat[-1, 60:] = 5.0
        obs = pd.DataFrame(rows, index=[f'{path.stem}_{i}' for i in range(len(rows))])
        var = pd.DataFrame({'feature_name': all_genes}, index=[f'ENSG{i:011d}' for i in range(len(all_genes))])
        ad = anndata.AnnData(X=sparse.csr_matrix(mat), obs=obs, var=var)
        ad.raw = ad.copy()
        ad.write_h5ad(path)

    source = tmp_path / 'source.h5ad'
    target = tmp_path / 'target.h5ad'
    # Pick donor names so S0 (validation under seed 2026) and S14 (train) both get injected cells.
    build_h5ad(source, SOURCE_LABELS, [f'S{i:02d}' for i in range(15)], 'Cell type')
    build_h5ad(target, TARGET_LABELS, [f'T{i:02d}' for i in range(5)], 'author_cell_type')

    vocab_path = tmp_path / 'vocab.json'
    vocab_path.write_text(json.dumps(vocab))
    protocol = yaml.safe_load((ROOT / 'configs/protocol_v1.yaml').read_text())
    protocol['data']['source']['sha256'] = _sha256(source)
    protocol['data']['target']['sha256'] = _sha256(target)
    protocol['features']['n_hvg'] = 40
    protocol['training_cells']['per_class_cap'] = 50
    protocol_path = tmp_path / 'protocol.yaml'
    protocol_path.write_text(yaml.safe_dump(protocol))

    prepared = tmp_path / 'prepared'
    res = _run('scripts/prepare.py', '--source', source, '--target', target, '--vocab', vocab_path,
               '--output-root', prepared, '--protocol', protocol_path)
    assert res.returncode == 0, res.stderr

    receipt = json.loads((prepared / 'prepare_receipt.json').read_text())
    assert receipt['n_zero_library_filtered']['source'] == 2
    assert receipt['n_zero_library_filtered']['target'] == 2
    assert sum(receipt['n_zero_hvg_filtered'].values()) >= 2

    for split in ('train', 'validation', 'target'):
        ad = anndata.read_h5ad(prepared / f'{split}.h5ad')
        assert (ad.obs['library'].to_numpy() > 0).all()
        assert (ad.obs['hvg_library'].to_numpy() > 0).all()
        assert (np.asarray(ad.X.sum(axis=1)).ravel() > 0).all()

    runs = tmp_path / 'runs'
    res2 = _run('scripts/run_methods.py', 'simple', '--prepared', prepared, '--output-root', runs,
                '--protocol', protocol_path)
    assert res2.returncode == 0, res2.stderr


def test_baselines_features_library_column_options():
    counts = sparse.csr_matrix(np.array([[10.0, 0.0], [5.0, 5.0]], dtype=np.float32))
    obs = pd.DataFrame({'library': [100.0, 200.0], 'hvg_library': [10.0, 10.0]})
    ad = anndata.AnnData(X=counts, obs=obs)
    f_full = baselines.features(ad, library_col='library').toarray()
    f_hvg = baselines.features(ad, library_col='hvg_library').toarray()
    assert np.allclose(f_full[0, 0], np.log1p(10.0 / 100.0 * 1e4))
    assert np.allclose(f_hvg[0, 0], np.log1p(10.0 / 10.0 * 1e4))


def test_audit_metadata_without_cell_type_column(tmp_path):
    """audit_metadata.py must not raise KeyError when obs lacks 'cell_type'."""
    counts = sparse.csr_matrix(np.array([[1, 2], [3, 0]], dtype=np.float32))
    obs = pd.DataFrame({'donor_id': ['D1', 'D2'], 'tissue': ['endometrium', 'endometrium'],
                        'author_cell_type': ['Lumenal', 'Myeloid']}, index=['c1', 'c2'])
    var = pd.DataFrame({'feature_name': ['G1', 'G2']}, index=['E1', 'E2'])
    ad = anndata.AnnData(X=counts, obs=obs, var=var)
    src = tmp_path / 'src.h5ad'
    tgt = tmp_path / 'tgt.h5ad'
    ad.write_h5ad(src)
    ad.write_h5ad(tgt)
    out = tmp_path / 'audit'
    res = _run('scripts/audit_metadata.py', '--source', src, '--target', tgt, '--output-root', out)
    assert res.returncode == 0, res.stderr
    report = json.loads((out / 'metadata_audit.json').read_text())
    assert report['source']['author_label_columns'] == ['author_cell_type']
    assert 'cell_type' not in report['source']


def test_kaggle_push_guards_and_smoke_substitution(tmp_path, monkeypatch):
    """push.py must exclude untracked files, require kernel name, and avoid undefined __SMOKE__."""
    spec = importlib.util.spec_from_file_location('kaggle_push', ROOT / 'kaggle/push.py')
    push = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(push)

    # Create an isolated git repo in tmp_path with one tracked file and one untracked file.
    repo = tmp_path / 'repo'
    repo.mkdir()
    subprocess.run(['git', 'init', '-q'], cwd=repo, check=True)
    (repo / 'tracked.py').write_text('x = 1\n')
    subprocess.run(['git', 'add', 'tracked.py'], cwd=repo, check=True)
    (repo / '_untracked_test_sentinel.tmp').write_text('sentinel')
    monkeypatch.setattr(push, 'ROOT', repo)
    files = push.tracked_files()
    assert files == ['tracked.py']
    assert '_untracked_test_sentinel.tmp' not in files
    monkeypatch.setattr(push, 'ROOT', ROOT)

    # Running `push.py kernel` without a kernel name must fail with CLI usage exit code 2 before touching kaggle CLI.
    res = _run('kaggle/push.py', 'kernel')
    assert res.returncode == 2
    assert 'name is required' in res.stderr

    # k2_scgpt.py must parse cleanly with zero undefined names and support smoke substitution.
    raw_k2 = (ROOT / 'kaggle/k2_scgpt.py').read_text()
    assert '__SMOKE__' not in raw_k2
    ast.parse(raw_k2)
    _, rendered = push.render_kernel_source('ct2', 2)
    assert 'SMOKE_DEFAULT = 2' in rendered
    ast.parse(rendered)


@pytest.mark.skipif(importlib.util.find_spec('torch') is None, reason='torch not installed')
def test_collator_per_cell_determinism_and_empty_predict_proba():
    """Validation Collator must produce identical per-cell subsamples across epochs and batch sizes,
    and predict_proba must handle n=0 cleanly."""
    import torch

    from celltransfer import scgpt_models as sm

    n_genes = 1500  # > MAX_LEN - 1 (1200) so subsampling triggers
    rng = np.random.default_rng(123)
    binned_vals = rng.integers(1, 51, size=(6, n_genes)).astype(np.float32)
    gene_ids = np.arange(10, 10 + n_genes)
    vocab = {sm.PAD: 0, sm.CLS: 1}

    val_collator = sm.Collator(binned_vals, gene_ids, vocab, pad_value=-2.0, seed=1000, deterministic=True)
    g_ep1, v_ep1 = val_collator(range(6))
    g_ep2, v_ep2 = val_collator(range(6))
    assert torch.equal(g_ep1, g_ep2)
    assert torch.equal(v_ep1, v_ep2)

    # Batching cells separately must yield the exact same gene subsample per cell as full-batch evaluation.
    g_single, v_single = val_collator([3])
    assert torch.equal(g_ep1[3], g_single[0])
    assert torch.equal(v_ep1[3], v_single[0])

    # Training collator (deterministic=False) draws distinct subsamples across epochs.
    train_collator = sm.Collator(binned_vals, gene_ids, vocab, pad_value=-2.0, seed=1000, deterministic=False)
    gt1, _ = train_collator([0])
    gt2, _ = train_collator([0])
    assert not torch.equal(gt1, gt2)

    # Empty batch and predict_proba(n=0) must return empty arrays without ValueError.
    ge, ve = val_collator([])
    assert ge.shape == (0, 0) and ve.shape == (0, 0)

    class DummyModel(torch.nn.Module):
        n_cls = 8

        def forward(self, genes, values, src_key_padding_mask=None, CLS=True):
            return {'cls_output': torch.zeros((genes.shape[0], self.n_cls))}

    probs0 = sm.predict_proba(DummyModel(), val_collator, 0, device='cpu')
    assert probs0.shape == (0, 8)

    if importlib.util.find_spec('scgpt') is not None:
        zero_ad = anndata.AnnData(X=sparse.csr_matrix(np.zeros((2, 10), dtype=np.float32)))
        with pytest.raises(ValueError, match='zero counts across selected HVGs'):
            sm.binned(zero_ad)
        empty_ad = anndata.AnnData(X=sparse.csr_matrix((0, 10), dtype=np.float32))
        assert sm.binned(empty_ad).shape == (0, 10)
