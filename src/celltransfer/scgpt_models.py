"""scGPT whole-human: frozen zero-shot CLS embeddings and CLS fine-tuning.

Fine-tuning follows scGPT tutorials/Tutorial_Annotation.ipynb (binned input,
CLS objective only, Adam lr 1e-4 eps 1e-4 with AMP, gradient clipping at 1,
StepLR gamma 0.9 per epoch, dropout 0.2). Deviations are fixed in the
protocol: 1201-token inputs, 16-cell batches with 2 accumulation steps, and
per-batch padding.

Note on library normalization: scGPT's ``Preprocessor(normalize_total=1e4)``
(used in ``binned()`` for M1) and ``get_batch_cell_embeddings`` (used in B3)
normalize counts across the supplied 3,000-HVG matrix, whereas B1/B2 normalize
by full-transcriptome ``obs['library']``. For M1's per-cell 51-bin quantile
binning, any positive per-cell scale factor is monotonic within a cell and
produces identical quantile bins; cells with zero counts across all 3,000 HVGs
must be filtered prior to ``binned()`` (enforced in ``scripts/prepare.py``).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .data import CLASSES

PAD, CLS = '<pad>', '<cls>'
MAX_LEN = 1201


def load_vocab(model_dir):
    from scgpt.tokenizer import GeneVocab
    vocab = GeneVocab.from_file(Path(model_dir)/'vocab.json')
    for token in [PAD, CLS, '<eoc>']:
        if token not in vocab:
            vocab.append_token(token)
    vocab.set_default_index(vocab[PAD])
    return vocab


def build_model(model_dir, vocab, n_cls, device, dropout=0.2):
    from scgpt.model import TransformerModel
    from scgpt.utils import load_pretrained
    cfg = json.loads((Path(model_dir)/'args.json').read_text())
    model = TransformerModel(
        len(vocab), cfg['embsize'], cfg['nheads'], cfg['d_hid'], cfg['nlayers'], nlayers_cls=cfg['n_layers_cls'],
        n_cls=n_cls, vocab=vocab, dropout=dropout, pad_token=PAD, pad_value=cfg['pad_value'], do_mvc=False,
        do_dab=False, use_batch_labels=False, domain_spec_batchnorm=False, input_emb_style='continuous',
        n_input_bins=cfg['n_bins'], cell_emb_style='cls', mvc_decoder_style='inner product', ecs_threshold=0.0,
        explicit_zero_prob=False, use_fast_transformer=False, pre_norm=False)
    load_pretrained(model, torch.load(Path(model_dir)/'best_model.pt', map_location='cpu'), verbose=False)
    return model.to(device), cfg


def binned(adata, n_bins=51):
    """Tutorial preprocessing: normalize_total 1e4 over supplied HVGs, log1p, per-cell 51-bin quantile binning."""
    if adata.n_obs == 0:
        return np.empty((0, adata.n_vars), dtype=np.float32)
    hvg_sums = np.asarray(adata.X.sum(axis=1)).ravel()
    if (hvg_sums <= 0).any():
        raise ValueError('cells with zero counts across selected HVGs must be filtered before binning')
    from scgpt.preprocess import Preprocessor
    work = adata.copy()
    Preprocessor(use_key='X', filter_gene_by_counts=False, filter_cell_by_counts=False, normalize_total=1e4,
                 result_normed_key='X_normed', log1p=True, result_log1p_key='X_log1p', subset_hvg=False,
                 binning=n_bins, result_binned_key='X_binned')(work, batch_key=None)
    values = work.layers['X_binned']
    return np.asarray(values.toarray() if hasattr(values, 'toarray') else values, dtype=np.float32)


class Collator:
    """Nonzero genes per cell, random 1200 if longer, CLS first, pad to the batch maximum.

    When ``deterministic=True`` (default, used for validation and target inference),
    gene subsampling for cells with ``> 1200`` nonzero HVGs is seeded deterministically
    by ``(seed, cell_index)`` so repeated evaluation across epochs or batch sizes
    never mutates validation subsamples. Training passes ``deterministic=False``
    so epochs draw fresh random 1200-gene subsets.
    """

    def __init__(self, binned_values, gene_ids, vocab, pad_value, seed, *, deterministic: bool = True):
        self.values, self.gene_ids = binned_values, np.asarray(gene_ids)
        self.pad_id, self.cls_id, self.pad_value = vocab[PAD], vocab[CLS], pad_value
        self.seed = int(seed)
        self.deterministic = deterministic
        self.rng = np.random.default_rng(self.seed)

    def __call__(self, indices):
        genes, values = [], []
        for i in indices:
            idx = int(i)
            row = self.values[idx]
            nz = np.flatnonzero(row > 0)
            if len(nz) > MAX_LEN-1:
                rng = np.random.default_rng([self.seed, idx]) if self.deterministic else self.rng
                nz = rng.choice(nz, size=MAX_LEN-1, replace=False)
            genes.append(np.concatenate([[self.cls_id], self.gene_ids[nz]]))
            values.append(np.concatenate([[0.0], row[nz]]))
        if not genes:
            return torch.empty((0, 0), dtype=torch.int64), torch.empty((0, 0), dtype=torch.float32)
        width = max(len(g) for g in genes)
        g = np.full((len(genes), width), self.pad_id, dtype=np.int64)
        v = np.full((len(genes), width), self.pad_value, dtype=np.float32)
        for k, (a, b) in enumerate(zip(genes, values, strict=True)):
            g[k, :len(a)], v[k, :len(b)] = a, b
        return torch.from_numpy(g), torch.from_numpy(v)


def _infer_n_cls(model) -> int:
    n_cls = getattr(model, 'n_cls', None)
    if n_cls is not None:
        return int(n_cls)
    cls_decoder = getattr(model, 'cls_decoder', None)
    if cls_decoder is not None:
        out_layer = getattr(cls_decoder, 'out_layer', None)
        if out_layer is not None and hasattr(out_layer, 'out_features'):
            return int(out_layer.out_features)
    return len(CLASSES)


@torch.no_grad()
def predict_proba(model, collator, n, device, batch_size=64):
    model.eval()
    if n <= 0:
        return np.empty((0, _infer_n_cls(model)), dtype=np.float32)
    out = []
    for begin in range(0, n, batch_size):
        genes, values = collator(range(begin, min(n, begin+batch_size)))
        genes, values = genes.to(device), values.to(device)
        with torch.cuda.amp.autocast(enabled=device.startswith('cuda')):
            logits = model(genes, values, src_key_padding_mask=genes.eq(collator.pad_id), CLS=True)['cls_output']
        out.append(torch.softmax(logits.float(), dim=1).cpu().numpy())
    return np.vstack(out)


def finetune(model, train_values, train_labels, gene_ids, vocab, cfg, *, device, seed, epochs=10, lr=1e-4,
             batch_size=16, accumulation=2, validate=None, max_minutes=None):
    """Train with the tutorial objective; keep the epoch with the best ``validate(model)``."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    amp = device.startswith('cuda')
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, eps=1e-4 if amp else 1e-8)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, 1, gamma=0.9)
    scaler = torch.cuda.amp.GradScaler(enabled=amp)
    criterion = nn.CrossEntropyLoss()
    collator = Collator(train_values, gene_ids, vocab, cfg['pad_value'], seed, deterministic=False)
    labels = torch.as_tensor(train_labels, dtype=torch.long)
    generator = torch.Generator().manual_seed(seed)
    history, best, start = [], {'score': -np.inf, 'epoch': 0, 'state': None}, time.perf_counter()
    for epoch in range(1, epochs+1):
        model.train()
        order = torch.randperm(len(labels), generator=generator).numpy()
        total, steps = 0.0, 0
        optimizer.zero_grad()
        for b, begin in enumerate(range(0, len(order), batch_size)):
            index = order[begin:begin+batch_size]
            genes, values = collator(index)
            genes, values = genes.to(device), values.to(device)
            with torch.cuda.amp.autocast(enabled=amp):
                logits = model(genes, values, src_key_padding_mask=genes.eq(collator.pad_id), CLS=True)['cls_output']
                loss = criterion(logits, labels[index].to(device))/accumulation
            scaler.scale(loss).backward()
            total += float(loss.detach())*accumulation
            steps += 1
            if (b+1) % accumulation == 0 or begin+batch_size >= len(order):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=not amp)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
        scheduler.step()
        record = {'epoch': epoch, 'train_loss': total/steps, 'minutes': (time.perf_counter()-start)/60}
        if validate is not None:
            record['validation_macro_f1'] = score = validate(model)
            if score > best['score']:
                best = {'score': score, 'epoch': epoch, 'state': {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}
        history.append(record)
        print(json.dumps(record), flush=True)
        if max_minutes and record['minutes'] >= max_minutes:
            break
    if best['state'] is not None:
        model.load_state_dict(best['state'])
    return {'best_epoch': best['epoch'], 'best_validation_macro_f1': best['score'], 'history': history}


@torch.no_grad()
def zero_shot_embeddings(model, cfg, vocab, adata, device, batch_size=64):
    """Official scGPT CLS cell embeddings (L2-normalized) with frozen pretrained weights."""
    from scgpt.tasks.cell_emb import get_batch_cell_embeddings
    model.eval()
    configs = dict(cfg, pad_token=PAD)
    return get_batch_cell_embeddings(adata, cell_embedding_mode='cls', model=model, vocab=vocab, max_length=MAX_LEN,
                                     batch_size=batch_size, model_configs=configs,
                                     gene_ids=np.asarray(adata.var.id_in_vocab), use_batch_labels=False)
