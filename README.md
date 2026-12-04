<h1 align="center">
  <img src="docs/assets/hero-overview.svg" width="100%"
       alt="Cross-study cell-type annotation in the human uterus. On four unseen endometrium donors (17,750 cells), kNN on 50 PCs achieved the highest macro F1 at 0.870, followed by fine-tuned scGPT at 0.854 and logistic regression at 0.850." />
</h1>

<p align="center">
  <a href="https://github.com/NingyuSUN/celltype-transfer/actions/workflows/ci.yml"><img alt="CI status" src="https://img.shields.io/github/actions/workflow/status/NingyuSUN/celltype-transfer/ci.yml?branch=main&amp;style=flat-square&amp;label=CI&amp;color=197A56&amp;labelColor=03522D" /></a>
  <a href="configs/protocol_v1.yaml"><img alt="Prespecified protocol" src="https://img.shields.io/badge/protocol-prespecified-197A56?style=flat-square&amp;labelColor=03522D" /></a>
  <a href="receipts/prediction_seal.json"><img alt="SHA-256 prediction seal" src="https://img.shields.io/badge/predictions-SHA--256%20sealed-03522D?style=flat-square&amp;labelColor=03522D" /></a>
  <a href="receipts/kaggle_ct2.json"><img alt="Kaggle T4 fine-tuning" src="https://img.shields.io/badge/Kaggle-T4-197A56?style=flat-square&amp;labelColor=03522D" /></a>
  <a href="locks/scgpt-cpu.txt"><img alt="Python 3.11" src="https://img.shields.io/badge/Python-3.11-197A56?style=flat-square&amp;labelColor=03522D" /></a>
  <a href="LICENSE"><img alt="MIT license" src="https://img.shields.io/badge/license-MIT-197A56?style=flat-square&amp;labelColor=03522D" /></a>
</p>

<p align="center"><a href="reports/v1/summary.tsv"><strong>Summary Scores</strong></a> · <a href="reports/v1/contrasts.tsv">Donor-Bootstrap Contrasts</a> · <a href="reports/v1/per_donor.tsv">Per-Donor Breakdown</a></p>

**Cell-Type Transfer** is a preregistered, SHA-256-sealed cross-study single-cell annotation benchmark in the human uterus transferring `8` harmonized cell classes from **Garcia-Alonso 2021** (`15` source donors) to newly profiled **PNAS 2024** target donors (`49,668` cells across `5` donors). On the primary endometrium cohort (`17,750` cells from `4` unseen donors), **50-PC $k$-nearest neighbours (`0.870` macro F1)** topped three-seed Kaggle T4 fine-tuned **scGPT (`0.854`)** and logistic regression (`0.850`), failing scGPT's prespecified superiority gate (`−0.016 [−0.021, +0.008]` vs $k$NN).

## Headline Findings

The primary endpoint weights `8` harmonized cell classes equally across **`17,750` endometrial cells (`4` unseen donors)**; the secondary endpoint adds myometrium (**`49,668` cells across `5` donors**):

| Method | Endometrium macro F1 | Endometrium balanced acc. | All tissues macro F1 |
|---|---:|---:|---:|
| **$k$NN on 50 principal components** | **`0.870`** | **`0.892`** | **`0.867`** |
| Fine-tuned `scGPT` (`3`-seed probability average) | `0.854` | `0.888` | `0.858` |
| Logistic regression (L2 on `3,000` training HVGs) | `0.850` | `0.888` | `0.859` |
| Frozen `scGPT` embeddings + logistic regression | `0.846` | `0.888` | `0.861` |
| Majority class | `0.053` | `0.125` | `0.039` |

Paired 95% donor-bootstrap intervals on endometrium cross zero for fine-tuned `scGPT` vs logistic regression (`+0.004 [−0.002, +0.032]`) and vs $k$NN (`−0.016 [−0.021, +0.008]`), while favouring $k$NN across both tissues (`−0.009 [−0.014, −0.002]`). Both neural and linear models share a dominant error mode: misclassifying endometrial myeloid cells as lymphoid (`327/1,739` in fine-tuned `scGPT`; `339/1,739` in logistic regression; [scGPT confusion](reports/v1/confusion_endometrium_M1_scgpt_finetune.tsv) · [logistic confusion](reports/v1/confusion_endometrium_B1_logistic_regression.tsv) · [limitations](docs/LIMITATIONS.md)).

<details>
<summary>View prespecified donor-bootstrap contrast summary across endometrium and all tissues</summary>

| Tissue scope | Candidate minus comparator | Macro F1 difference [95% donor-bootstrap CI] | Superiority gate |
|---|---|---:|---|
| Endometrium (`17,750` cells, `4` donors) | Fine-tuned `scGPT` − Logistic regression | `+0.004 [−0.002, +0.032]` | Not met |
| Endometrium (`17,750` cells, `4` donors) | Fine-tuned `scGPT` − `50`-PC $k$NN | `−0.016 [−0.021, +0.008]` | Not met |
| All uterus (`49,668` cells, `5` donors) | Fine-tuned `scGPT` − `50`-PC $k$NN | `−0.009 [−0.014, −0.002]` | Favours $k$NN |

Full contrast tables and per-class scores are in [reports/v1/contrasts.tsv](reports/v1/contrasts.tsv) and [reports/v1/summary.tsv](reports/v1/summary.tsv).

</details>

## 30-Second Quickstart

Inspect [reports/v1/per_donor.tsv](reports/v1/per_donor.tsv) directly without installing packages, or run the pinned Python 3.11 lint and synthetic smoke suite from the repository root with `uv`:

```bash
uv venv -q --python 3.11 .venv && source .venv/bin/activate
uv pip install -q -r locks/scgpt-cpu.txt --extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match
uv pip install -q --no-deps scgpt==0.2.4
uv pip install -q ruff
ruff check . && pytest -q
```

Expected stdout verification (prepares label-free target inputs, filters zero-library/zero-HVG cells, checks `Collator` per-cell determinism, and runs baselines):

```text
All checks passed!
6 passed, 1 skipped
```

<details>
<summary>Run full whole-human scGPT checkpoint sealing and Kaggle T4 reproduction (ct1 to ct3)</summary>

Set `SCGPT_MODEL_DIR` to the hash-checked official whole-human checkpoint directory before `pytest -q` (`7 passed`, exercising `scGPT` fine-tuning, prediction sealing, and evaluation; see [`kaggle/k1_prepare.py`](kaggle/k1_prepare.py)).

For full public-data reproduction on CELLxGENE inputs, Kaggle kernels execute sequentially via [`kaggle/push.py`](kaggle/push.py):
1. **`ct1`** ([`kaggle/k1_prepare.py`](kaggle/k1_prepare.py)): SHA-256 input verification, label-free target staging, and simple baselines ([`receipts/prepare_receipt.json`](receipts/prepare_receipt.json), [`receipts/runs/simple.json`](receipts/runs/simple.json)).
2. **`ct2` &amp; `ct2b`** ([`kaggle/k2_scgpt.py`](kaggle/k2_scgpt.py), [`kaggle/k2b_refit.py`](kaggle/k2b_refit.py)): 3-seed Kaggle T4 fine-tuning and CPU head refit on saved frozen embeddings ([`receipts/kaggle_ct2.json`](receipts/kaggle_ct2.json), [`receipts/kaggle_ct2b.json`](receipts/kaggle_ct2b.json)).
3. **`ct3`** ([`kaggle/k3_evaluate.py`](kaggle/k3_evaluate.py)): seal verification and donor-bootstrap scoring ([`receipts/kaggle_ct3.json`](receipts/kaggle_ct3.json)).

</details>

## How the Cross-Study Benchmark Works

| Stage | Module / Script | Leak-Free &amp; Determinism Guarantee |
|---|---|---|
| **1. Strict Cross-Study Split** | [`scripts/audit_metadata.py`](scripts/audit_metadata.py) · [`configs/label_map.tsv`](configs/label_map.tsv) | Harmonizes `8` author cell classes across `15` Garcia-Alonso 2021 source donors (`12` train, `3` validation) and `5` newly profiled PNAS 2024 target donors, excluding integrated overlapping files. |
| **2. Training-Only `3,000` HVGs** | [`scripts/prepare.py`](scripts/prepare.py) · [`src/celltransfer/baselines.py`](src/celltransfer/baselines.py) | Selects `3,000` highly variable genes strictly on the `22,871` training cells (`12` donors), removes zero-library/zero-HVG cells, and strips target labels prior to inference. |
| **3. 3-Seed T4 `scGPT` &amp; Collator** | [`kaggle/k2_scgpt.py`](kaggle/k2_scgpt.py) · [`src/celltransfer/scgpt_models.py`](src/celltransfer/scgpt_models.py) | Deterministic validation `Collator` guarantees identical per-cell gene subsampling across batch sizes; retains best validation macro-F1 epoch per seed and averages `3`-seed probabilities. |
| **4. Pre-Test Seal &amp; Donor Bootstrap** | [`scripts/seal.py`](scripts/seal.py) · [`scripts/evaluate.py`](scripts/evaluate.py) | Verifies prediction and target `.h5ad` SHA-256 digests ([`receipts/prediction_seal.json`](receipts/prediction_seal.json)) before deriving target labels and resampling whole donors with replacement. |

## Documentation &amp; Artifacts

| Resource | Entry point |
|---|---|
| Protocol &amp; public data hashes | [Prespecified protocol &amp; CELLxGENE SHA-256s](configs/protocol_v1.yaml) · [Metadata audit](reports/m0_metadata_audit) · [Label harmonization map](configs/label_map.tsv) |
| Sealed predictions &amp; receipts | [Preparation receipt](receipts/prepare_receipt.json) · [Prediction seal](receipts/prediction_seal.json) · [All run receipts](receipts) |
| Benchmark scores &amp; contrasts | [Summary table](reports/v1/summary.tsv) · [Summary JSON](reports/v1/summary.json) · [Paired donor-bootstrap contrasts](reports/v1/contrasts.tsv) · [Per-donor scores](reports/v1/per_donor.tsv) |
| Kaggle &amp; local execution | [Prepare](kaggle/k1_prepare.py) · [Fine-tune](kaggle/k2_scgpt.py) · [Frozen refit](kaggle/k2b_refit.py) · [Evaluate](kaggle/k3_evaluate.py) · [Pinned lockfiles](locks) · [Limitations](docs/LIMITATIONS.md) |

## Scope &amp; License

Retrospective computational benchmark on two public human uterus atlases; results characterize cross-study label transfer across `8` shared lineages rather than novel cell-state discovery ([limitations](docs/LIMITATIONS.md)). Code is released under the [MIT License](LICENSE).
