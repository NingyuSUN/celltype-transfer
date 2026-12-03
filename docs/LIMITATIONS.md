# Limits of the human uterus transfer benchmark

## Which cells enter the comparison?

The source is the Garcia-Alonso 2021 endometrium study (100,307 cells, 15 donors).
The PNAS 2024 target file contains 50,992 cells from five newly profiled donors.
The larger PNAS integrated file includes source donors A13, A30 and E1–E3 and was
excluded. Source and target donor IDs were checked for overlap. The protocol pins
both CELLxGENE files and the whole-human scGPT checkpoint by hash. [Protocol and source files](../configs/protocol_v1.yaml)

The primary analysis includes 17,750 endometrial cells from four target donors.
The secondary analysis adds myometrium and includes 49,668 cells from all five.
The label map excluded 557 endometrial cells and 1,324 cells across both tissues.
Pooling the tissues therefore changes both the cell composition and the donors
contributing to the score. [Target counts and exclusions](../reports/v1/summary.json)

## What the labels measure

The studies assign different ontology terms to some corresponding populations.
For example, the target ontology describes “Lumenal” cells as multiciliated,
while the author label identifies luminal epithelium. The metadata audit preceded
fitting and informed the map from author labels to eight coarse classes.
Ambiguous populations and target labels without a source counterpart were excluded.
Performance measures agreement with this map. Finer subtypes, unseen populations
and clinical annotation remain outside the evaluation. [Audit](../reports/m0_metadata_audit) · [Label map](../configs/label_map.tsv)

Endometrial uterine smooth muscle has only 109 labelled cells, and its F1 ranged
from 0.51 to 0.61 across methods. Some errors recur across classifiers, including
myeloid cells called lymphoid and epithelial cells called ciliated. The comparison
cannot determine how much of that disagreement comes from biology, annotation or
model error. [Class scores](../reports/v1/summary.tsv) · [Confusion tables](../reports/v1)

## How much uncertainty the donors support

Macro F1 weights the classes present in each scored subset equally. The paired
bootstrap resampled donors with all their cells in 2,000 draws. Alongside the
three prespecified contrasts (`M1_minus_B1`, `M1_minus_B3`, and `B3_minus_B1`),
`scripts/evaluate.py` and `reports/v1/contrasts.tsv` also report `M1_minus_B2`
so fine-tuned scGPT is compared directly against kNN on 50 PCs. With four primary
donors and five secondary donors, the intervals are coarse and asymmetric. They
describe variation among these donors within a single target study. A lower
bound above zero was required to claim superiority. Fine-tuned scGPT did not
clear that rule against logistic regression, kNN or frozen scGPT on endometrium.
[Bootstrap contrasts](../reports/v1/contrasts.tsv) · [Donor scores](../reports/v1/per_donor.tsv)

## Normalization, hyperparameter boundaries and post-results hardening

All model, hyperparameter and epoch choices used source validation donors.
In the v1 benchmark run, HVG selection and the simple baselines
(`B1_logistic_regression` and `B2_knn_pca`) normalized the 3,000 HVG counts by
full-transcriptome library size (`obs.library`, `log1p(count / obs.library * 1e4)`),
whereas the scGPT methods (`B3_scgpt_zero_shot` via `get_batch_cell_embeddings`
and `M1_scgpt_finetune` via `scgpt.preprocess.Preprocessor`) applied
`normalize_total=1e4` over the 3,000-HVG count matrix (`M1`'s per-cell 51-bin
quantile binning is invariant to any positive per-cell library denominator,
whereas `B3`'s continuous HVG-subset CP10k differs slightly from full-transcriptome
CP10k).

When the logistic classifiers selected boundary values for regularization, amendment
A1 widened their grids. A2 widened the frozen-embedding classifier's grid again
and refitted it on saved embeddings. By contrast, `B2_knn_pca` selected the lower
boundary `k=5` of its prespecified grid `[5, 15, 50]` on validation donors
(`0.9466` vs `0.9376` at `k=15` and `0.9266` at `k=50`) without extending the
grid to `k < 5`. The predictions were resealed before the target labels were
derived for scoring. [Amendment log](../configs/protocol_v1.yaml) · [Prediction seal](../receipts/prediction_seal.json)

The committed v1 study artifacts (`receipts/prepare_receipt.json` with all 50,992
target cells, `receipts/prediction_seal.json`, `receipts/runs/*`, and
`reports/v1/*`) reflect the frozen October 2026 Kaggle execution prior to
post-publication software hardening (amendment `A3_2026-12-03`): in that run,
validation `Collator` instances used a single stateful RNG across epochs when a
cell exceeded 1,200 nonzero HVGs, and `prepare.py` did not yet emit
`n_zero_*_filtered` fields. For prospective runs on new datasets, `prepare.py`
and `scgpt_models.binned()` now filter/guard positive full-transcriptome and
3,000-HVG counts across all splits (recording `obs.hvg_library`), validation/target
`Collator` subsampling is seeded deterministically per cell `(seed, cell_index)`,
and `predict_proba` guards empty (`n=0`) batches.

The whole-human scGPT fine-tuning recipe was constrained by T4 memory. It used
1,201-token inputs, batches of 16 with two accumulation steps, and PyTorch
attention. The three seeds retained epochs 8, 10 and 8. Other fine-tuning budgets,
foundation models, organs and study pairs require separate evaluation.
For the Kaggle workflow (`ct1` -> `ct2` -> `ct2b` -> `ct3`), CT1's preparation
receipt and simple-baseline fit record are stored directly in
[prepare_receipt.json](../receipts/prepare_receipt.json) and
[simple.json](../receipts/runs/simple.json) (no separate `kaggle_ct1.json`
wrapper was archived), alongside the kernel wrapper receipts
[kaggle_ct2.json](../receipts/kaggle_ct2.json),
[kaggle_ct2b.json](../receipts/kaggle_ct2b.json), and
[kaggle_ct3.json](../receipts/kaggle_ct3.json).
[Fit records](../receipts/runs) · [Kaggle GPU receipt](../receipts/kaggle_ct2.json)

The local pytest fixture exercises software on synthetic counts. The reported
transfer scores come from the sealed public-data evaluation on Kaggle.
The datasets, checkpoint and dependencies retain their own terms.
[Evaluation kernel](../kaggle/k3_evaluate.py) · [Code license](../LICENSE)
