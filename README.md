<p align="center">
  <img src="docs/assets/hero-overview.svg" width="100%" alt="Cross-study cell-type annotation in the human uterus. On four unseen endometrium donors, kNN on 50 PCs had the highest macro F1 at 0.870, followed by fine-tuned scGPT at 0.854 and logistic regression at 0.850." />
</p>

<p align="center">
  <a href="configs/protocol_v1.yaml">
    <img alt="Prespecified protocol" src="https://img.shields.io/badge/protocol-prespecified-197A56?style=flat-square&amp;labelColor=03522D" /></a>
  <a href="receipts/kaggle_ct2.json">
    <img alt="Kaggle T4 fine-tuning" src="https://img.shields.io/badge/Kaggle-T4-197A56?style=flat-square&amp;labelColor=03522D" /></a>
  <a href="locks/scgpt-cpu.txt">
    <img alt="Python 3.11" src="https://img.shields.io/badge/Python-3.11-197A56?style=flat-square&amp;labelColor=03522D" /></a>
  <a href="LICENSE">
    <img alt="MIT license" src="https://img.shields.io/badge/license-MIT-197A56?style=flat-square&amp;labelColor=03522D" /></a>
</p>

This prespecified cross-study benchmark trained scGPT and simple classifiers on the
same human uterus cells and sealed their predictions before scoring new donors.
On endometrium, **k-nearest neighbours (kNN) on 50 principal components** had the highest
macro F1 at **0.870**, followed by fine-tuned scGPT at 0.854 and logistic regression at 0.850.

## Key Findings

The primary endpoint gives equal weight to eight harmonized cell classes across
**17,750 endometrial cells from four target donors**. The secondary analysis adds
myometrium, bringing the total to **49,668 cells from five donors**.

| Method | Endometrium macro F1 | Endometrium balanced accuracy | All tissues macro F1 |
|---|---:|---:|---:|
| kNN on 50 principal components | **0.870** | **0.892** | **0.867** |
| Fine-tuned scGPT, three-seed probability average | 0.854 | 0.888 | 0.858 |
| Logistic regression | 0.850 | 0.888 | 0.859 |
| Frozen scGPT embeddings + logistic regression | 0.846 | 0.888 | 0.861 |
| Majority class | 0.053 | 0.125 | 0.039 |

The paired endometrium difference for fine-tuned scGPT versus logistic regression
was **+0.004 [−0.002, +0.032]** in macro F1. Its difference from kNN was
**−0.016 [−0.021, +0.008]**. Both 95% donor-bootstrap intervals cross zero.
Across both tissues the interval favoured kNN (−0.009 [−0.014, −0.002] for scGPT
minus kNN). [Scores](reports/v1/summary.tsv) · [Paired contrasts](reports/v1/contrasts.tsv)

## 30-Second Quickstart

Open the [per-donor scores](reports/v1/per_donor.tsv) to inspect individual donors
without installing anything. For the local synthetic smoke test, use Python 3.11
and uv from the repository root.

```bash
uv venv -q --python 3.11 .venv
source .venv/bin/activate
uv pip install -q -r locks/scgpt-cpu.txt --extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match
uv pip install -q --no-deps scgpt==0.2.4
pytest
```

The test prepares label-free target inputs and runs the simple baselines.
Set `SCGPT_MODEL_DIR` to the official whole-human checkpoint directory before running
`pytest` to include scGPT, prediction sealing and evaluation. The preparation kernel
downloads and hash-checks the checkpoint. [Checkpoint setup](kaggle/k1_prepare.py)

For the public-data run, the Kaggle kernels execute in order `ct1`, `ct2`, `ct2b`,
then `ct3` (CT1's preparation and simple-baseline records are committed in
`receipts/prepare_receipt.json` and `receipts/runs/simple.json`, alongside kernel
receipts `receipts/kaggle_ct2.json`, `kaggle_ct2b.json`, and `kaggle_ct3.json`).
The CPU refit uses the embeddings saved by the GPU run. [Kernel launcher](kaggle/push.py)

## Benchmark Design

- **Study split.** Garcia-Alonso 2021 supplies 15 source donors. The PNAS 2024 target
  file contains five newly profiled donors. The protocol excludes an integrated file
  containing source donors.
- **Shared training data.** Every method sees the same 22,871 cells from 12 training
  donors. Three other source donors determine model settings and checkpoint selection.
  Training cells determine the 3,000 highly variable genes.
- **Fine-tuning.** The whole-human scGPT checkpoint was fine-tuned on Kaggle T4 GPUs.
  Each of three seeds retained the epoch with the best validation macro F1. Their
  per-cell class probabilities were averaged before scoring.
- **Label handling.** A metadata audit reconciled study-specific author labels.
  The evaluator verified the prediction and target-file hashes before deriving target
  labels for scoring. Paired bootstrap draws resampled donors with all their cells.

In the primary cohort, logistic regression labelled 339 of 1,739 myeloid cells as
lymphoid. Fine-tuned scGPT made the same error in 327. [Logistic regression errors](reports/v1/confusion_endometrium_B1_logistic_regression.tsv) · [scGPT errors](reports/v1/confusion_endometrium_M1_scgpt_finetune.tsv)

## Documentation & Artifacts

| Inspect | Evidence |
|---|---|
| Study design and public data | [Protocol, CELLxGENE file URLs and SHA256 hashes](configs/protocol_v1.yaml) |
| Label harmonization | [Metadata audit](reports/m0_metadata_audit) · [Author label map with rationales](configs/label_map.tsv) |
| Splits and predictions | [Donor and feature counts](receipts/prepare_receipt.json) · [Prediction seal](receipts/prediction_seal.json) |
| Evaluation | [Class and method scores](reports/v1/summary.tsv) · [Counts and exclusions](reports/v1/summary.json) · [Donor-bootstrap intervals](reports/v1/contrasts.tsv) |
| Kaggle workflow | [Prepare](kaggle/k1_prepare.py) · [Fine-tune](kaggle/k2_scgpt.py) · [Refit on frozen embeddings](kaggle/k2b_refit.py) · [Evaluate](kaggle/k3_evaluate.py) |
| Runtime and licensing | [Run receipts](receipts) · [Pinned environments](locks) · [MIT code license](LICENSE) |
| Interpretation | [Limitations, label exclusions and protocol amendments](docs/LIMITATIONS.md) |
