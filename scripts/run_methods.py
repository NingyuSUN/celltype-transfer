"""Fit one method family on prepared inputs; write target probabilities (never target labels).

  run_methods.py simple      --prepared P --output-root O            (M0, B1, B2; CPU)
  run_methods.py zero_shot   --prepared P --model-dir M --output-root O   (B3)
  run_methods.py finetune    --prepared P --model-dir M --seed S --output-root O   (M1)
  run_methods.py zero_shot_refit --prepared P --embeddings E --output-root O   (B3 classifier only, amendment A2)
"""
import argparse
import hashlib
import json
import platform
import time
from pathlib import Path

import anndata
import numpy as np
import yaml

from celltransfer.data import CLASSES
from celltransfer.metrics import macro_f1

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('family', choices=['simple', 'zero_shot', 'zero_shot_refit', 'finetune'])
    parser.add_argument('--embeddings', type=Path, help='zero_shot_refit: saved zero_shot_embeddings.npz')
    parser.add_argument('--prepared', type=Path, required=True)
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--model-dir', type=Path)
    parser.add_argument('--seed', type=int)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--epochs', type=int, help='engineering smoke runs only; recorded')
    parser.add_argument('--limit-cells', type=int, help='engineering smoke runs only; recorded')
    parser.add_argument('--protocol', type=Path, default=ROOT/'configs/protocol_v1.yaml')
    args = parser.parse_args()
    protocol = yaml.safe_load(args.protocol.read_text())
    if protocol['status'] != 'PRESPECIFIED_AFTER_METADATA_AUDIT_BEFORE_ANY_FIT':
        raise ValueError('protocol is not prespecified')
    train, val, target = (anndata.read_h5ad(args.prepared/f'{n}.h5ad') for n in ['train', 'validation', 'target'])
    if 'cell_class' in target.obs:
        raise ValueError('target inputs must not carry labels')
    if args.limit_cells:
        train, val, target = (a[:args.limit_cells].copy() for a in (train, val, target))
    y_train, y_val = train.obs.cell_class.to_numpy(), val.obs.cell_class.to_numpy()
    started = time.perf_counter()
    methods = protocol['methods']
    out = args.output_root/'predictions'
    out.mkdir(parents=True, exist_ok=True)
    record = {
        'family': args.family,
        'seed': args.seed,
        'smoke': {'epochs': args.epochs, 'limit_cells': args.limit_cells},
        'engineering_smoke': bool(args.epochs or args.limit_cells),
        'python': platform.python_version(),
        'target_labels_loaded': False,
    }
    if args.family == 'simple':
        from celltransfer.baselines import run_simple
        probs, info = run_simple(train, val, target, lr_candidates=methods['B1_logistic_regression']['C_candidates'],
                                 k_candidates=methods['B2_knn_pca']['k_candidates'])
        name = 'simple'
    elif args.family == 'zero_shot_refit':
        # Amendment A2: refit the B3 classifier on the frozen embeddings saved by the zero_shot run.
        from celltransfer.baselines import run_embedding_classifier
        with np.load(args.embeddings, allow_pickle=False) as z:
            e_train, e_val, e_target = z['train'], z['validation'], z['target']
        if (len(e_train), len(e_val), len(e_target)) != (train.n_obs, val.n_obs, target.n_obs):
            raise ValueError('saved embeddings do not match the prepared cells')
        p, info = run_embedding_classifier(e_train, y_train, e_val, y_val, e_target,
                                           lr_candidates=methods['B3_scgpt_zero_shot']['C_candidates'])
        info['embeddings_sha256'] = hashlib.sha256(args.embeddings.read_bytes()).hexdigest()
        probs, name = {'B3_scgpt_zero_shot': p}, 'zero_shot'
    else:
        import torch

        from celltransfer import scgpt_models as sm
        vocab = sm.load_vocab(args.model_dir)
        record.update(torch=torch.__version__, cuda=torch.version.cuda,
                      gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
        if args.family == 'zero_shot':
            from celltransfer.baselines import run_embedding_classifier
            model, cfg = sm.build_model(args.model_dir, vocab, 1, args.device)
            e_train, e_val, e_target = (sm.zero_shot_embeddings(model, cfg, vocab, a, args.device)
                                        for a in (train, val, target))
            p, info = run_embedding_classifier(e_train, y_train, e_val, y_val, e_target,
                                               lr_candidates=methods['B3_scgpt_zero_shot']['C_candidates'])
            probs, name = {'B3_scgpt_zero_shot': p}, 'zero_shot'
            np.savez_compressed(out/'zero_shot_embeddings.npz', train=e_train, validation=e_val, target=e_target)
        else:
            if args.seed not in methods['M1_scgpt_finetune']['seeds']:
                raise ValueError('seed is not prespecified')
            model, cfg = sm.build_model(args.model_dir, vocab, len(CLASSES), args.device,
                                        dropout=methods['M1_scgpt_finetune']['settings']['dropout'])
            index = {c: i for i, c in enumerate(CLASSES)}
            ids = np.asarray(train.var.id_in_vocab)
            v_train, v_val, v_target = (sm.binned(a) for a in (train, val, target))
            val_collator = sm.Collator(v_val, ids, vocab, cfg['pad_value'], seed=args.seed+1000, deterministic=True)

            def validate(m):
                if len(y_val) == 0:
                    return 0.0
                preds = np.asarray(CLASSES)[sm.predict_proba(m, val_collator, len(y_val), args.device).argmax(1)]
                return macro_f1(y_val, preds)

            settings = methods['M1_scgpt_finetune']['settings']
            info = sm.finetune(model, v_train, [index[c] for c in y_train], ids, vocab, cfg, device=args.device,
                               seed=args.seed, epochs=args.epochs or settings['epochs'], lr=settings['lr'],
                               validate=validate)
            target_collator = sm.Collator(v_target, ids, vocab, cfg['pad_value'], seed=args.seed+2000, deterministic=True)
            probs = {'M1_scgpt_finetune': sm.predict_proba(model, target_collator, target.n_obs, args.device)}
            name = f'finetune_s{args.seed}'
    np.savez_compressed(out/f'{name}.npz', cell_id=target.obs_names.to_numpy().astype(str), classes=np.asarray(CLASSES),
                        **probs)
    record.update(info=info, seconds=time.perf_counter()-started, methods=list(probs), n_target=int(target.n_obs))
    (out/f'{name}.json').write_text(json.dumps(record, indent=2, default=float)+'\n')
    print(json.dumps({'family': args.family, 'seconds': record['seconds']}))


if __name__ == '__main__':
    main()
