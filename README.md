# Cross-study cell-type transfer in the human uterus: fine-tuned scGPT versus simple baselines

**Does fine-tuning a single-cell foundation model annotate an independent study better than simple models trained on the same cells?** Here, no reliable gain was found. Fine-tuned scGPT (whole-human checkpoint, three seeds, run on Kaggle T4 GPUs) matched logistic regression and was slightly below a k-nearest-neighbour classifier on PCA.

Train: Garcia-Alonso et al. 2021 (15 donors) · Test: PNAS 2024, five newly profiled donors · 8 harmonized cell classes · predictions sealed before target labels were read

## Result

Primary endpoint: macro F1 over the eight classes on target-study **endometrium** cells (17,750 cells, 4 donors with endometrium). Secondary: all target cells, adding myometrium (49,668 cells, 5 donors).

| Method | Endometrium macro F1 | Balanced accuracy | All tissues macro F1 |
|---|---:|---:|---:|
| Majority class | 0.053 | 0.125 | 0.039 |
| Logistic regression (B1) | 0.850 | 0.888 | 0.859 |
| kNN on 50 PCs (B2) | **0.870** | **0.892** | **0.867** |
| scGPT zero-shot embedding + logistic regression (B3) | 0.846 | 0.888 | 0.861 |
| scGPT fine-tuned, 3-seed mean (M1) | 0.854 | 0.888 | 0.858 |

Paired donor-bootstrap differences in macro F1 (2,000 draws; positive favours the first method):

| Comparison | Endometrium | All tissues |
|---|---|---|
| M1 − B1 | +0.004 [−0.002, +0.032] | −0.001 [−0.004, +0.032] |
| M1 − B3 | +0.008 [−0.005, +0.027] | −0.003 [−0.009, +0.000] |
| B3 − B1 | −0.004 [−0.012, +0.031] | +0.001 [−0.003, +0.042] |
| M1 − B2 | −0.016 [−0.021, +0.008] | −0.009 [−0.014, −0.002] |

The prespecified superiority rule (lower bound above zero) is not met for fine-tuned scGPT against any baseline. Against kNN the all-tissue interval lies below zero. With four or five donors the intervals are coarse and asymmetric; they describe these donors, not a population of studies.

## Where the errors are

All methods make the same mistakes, which points to differences between the two studies' annotations and biology rather than to model capacity:

| Error (endometrium) | LR | scGPT fine-tuned |
|---|---:|---:|
| myeloid predicted as lymphoid | 339 / 1,739 | 327 / 1,739 |
| epithelial predicted as ciliated | 293 / 4,171 | 270 / 4,171 |
| stromal/fibroblast predicted as perivascular | 387 / 4,790 | 290 / 4,790 |

Uterine smooth muscle is the weakest class for every method (F1 0.51–0.61). It has only 109 endometrial cells in the target study and is mostly myometrial. Fine-tuning gave the best perivascular F1 (0.79); kNN was best or tied in six of eight classes. Per-class, per-donor and confusion tables are in [reports/v1](reports/v1).

## Design

The machine-readable protocol is [protocol_v1.yaml](configs/protocol_v1.yaml).

- **Data.** Source: CELLxGENE dataset `9ddea8d9…` (Garcia-Alonso 2021, endometrium, 100,307 cells, 15 donors). Target: `8f3e7fcf…` (PNAS 2024, five new donors, 50,992 cells, endometrium and myometrium). Both files are SHA256-pinned. The PNAS 20-donor integrated dataset contains source donors A13, A30 and E1–E3 and is excluded; source and target donor IDs are checked to be disjoint.
- **Labels.** A metadata-only audit ([reports/m0_metadata_audit](reports/m0_metadata_audit)) showed inconsistent CELLxGENE ontology terms across the studies (for example, endometrial stroma curated as *stromal cell of ovary*, and target "Lumenal" epithelium as *multiciliated*). Author labels are therefore mapped to eight coarse classes in [label_map.tsv](configs/label_map.tsv), with a rationale per row. Unmapped labels are errors; ambiguous labels without a source counterpart are excluded and counted.
- **Splits.** Three source donors chosen by seed (A13, E1, SAMN15049048; 44,045 cells) are the validation set for every hyperparameter, epoch and candidate choice. Training uses at most 4,000 cells per class from the remaining 12 donors (22,871 cells), the same cells for every method.
- **Features.** Genes present in both studies and in the scGPT vocabulary (21,016); 3,000 HVGs selected on training cells only.
- **Leakage boundary.** Target inputs are written without labels. Every method writes target probabilities, which are sealed by SHA256. Only then does the evaluation kernel re-download the target file, verify its hash, and derive labels.

### Methods

- **B1** multinomial L2 logistic regression on scaled log-CP10k HVGs; **B2** kNN on 50 training-fitted PCs; **M0** majority class.
- **B3** scGPT whole-human CLS embeddings from the official `get_batch_cell_embeddings`, frozen, with logistic regression.
- **M1** scGPT whole-human fine-tuned with the CLS objective, following the official annotation tutorial (binned input with 51 bins, Adam with lr 1e-4, AMP, dropout 0.2, StepLR 0.9, 10 epochs). Deviations made for a 16 GB T4: 1,201-token inputs, which equals the checkpoint's pretraining length; batches of 16 with 2 accumulation steps; PyTorch attention instead of flash-attn. The epoch with the best validation macro F1 is kept (epochs 8, 10, 8). Final predictions average the three seeds' probabilities.

Validation macro F1 (source donors): B1 0.951, B2 0.947, B3 0.945, M1 0.948–0.949 per seed. The drop to about 0.85 on the target study is the cross-study gap.

### Amendments (validation information only, before target labels were read)

| ID | Change | Reason |
|---|---|---|
| A1 | B1/B3 C grid widened from 0.01–1 to 0.001–100 | B1 chose the lower bound, B3 the upper bound |
| A2 | B3 C grid widened to 10⁴; classifier refitted on the saved frozen embeddings | B3 again chose the upper bound; C = 100 is now interior |

## Limitations

This tests one tissue, two studies, eight coarse classes, one foundation model, and one fine-tuning recipe constrained to a T4. It says nothing about rare or novel cell types, finer annotation levels, other foundation models (Geneformer, scFoundation, UCE) or larger fine-tuning budgets. The coarse label map is itself a modelling choice, and part of the residual error is plausibly annotation disagreement between studies. Donor-level uncertainty rests on four or five donors.

## Reproduce

Everything ran on Kaggle; receipts with GPU, driver, package versions, wall time and hashes are in [receipts](receipts).

| Kernel | Hardware | Wall time | Work |
|---|---|---|---|
| [k1_prepare.py](kaggle/k1_prepare.py) | CPU | ~25 min | downloads, tests, preparation, B1/B2 |
| [k2_scgpt.py](kaggle/k2_scgpt.py) | T4 ×2 | ~2.5 h | B3 embeddings, M1 three seeds, seal |
| [k2b_refit.py](kaggle/k2b_refit.py) | CPU | ~5 min | amendment A2 refit, reseal |
| [k3_evaluate.py](kaggle/k3_evaluate.py) | CPU | ~2 h | target labels, metrics, donor bootstrap (2,000 draws × 8 comparisons) |

`python kaggle/push.py code` uploads the code as a private dataset; `python kaggle/push.py kernel ct1` (then ct2, ct2b, ct3) runs each step. Environments are pinned in [locks](locks) (torch 2.1.2, torchtext 0.16.2, scgpt 0.2.4 installed without dependencies). Locally, `pytest` runs the label, split and end-to-end pipeline tests on synthetic CELLxGENE-shaped data; set `SCGPT_MODEL_DIR` to include the scGPT steps on CPU.

## Sources

- Garcia-Alonso L. et al. Mapping the temporal and spatial dynamics of the human endometrium in vivo and in vitro. *Nat Genet* 53, 1698–1711 (2021). CELLxGENE collection 32f2fd23-ec74-486f-9544-e5b2f41725f5.
- Cellular heterogeneity and dynamics of the human uterus in healthy premenopausal women. *PNAS* (2024). CELLxGENE collection ab6823e0-506e-461b-b1f9-d30e69a01687.
- Cui H. et al. scGPT: toward building a foundation model for single-cell multi-omics using generative AI. *Nat Methods* 21, 1470–1480 (2024). Code and checkpoints: [bowang-lab/scGPT](https://github.com/bowang-lab/scGPT).

## License

Code and documentation: [MIT](LICENSE), copyright 2026 Ningyu Sun. The CELLxGENE datasets, the scGPT checkpoint and third-party packages keep their own terms and are not redistributed here.
