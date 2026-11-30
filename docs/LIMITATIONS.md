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
bootstrap resampled donors with all their cells in 2,000 draws. With four primary
donors and five secondary donors, the intervals are coarse and asymmetric. They
describe variation among these donors within a single target study. A lower
bound above zero was required to claim superiority. Fine-tuned scGPT did not
clear that rule against logistic regression or frozen scGPT on endometrium.
[Bootstrap contrasts](../reports/v1/contrasts.tsv) · [Donor scores](../reports/v1/per_donor.tsv)

## Model choice and execution

All model, hyperparameter and epoch choices used source validation donors.
When the logistic classifiers selected boundary values for regularization, amendment
A1 widened their grids. A2 widened the frozen-embedding classifier's grid again
and refitted it on saved embeddings. The predictions were resealed before the
target labels were derived for scoring. [Amendment log](../configs/protocol_v1.yaml) · [Prediction seal](../receipts/prediction_seal.json)

The whole-human scGPT fine-tuning recipe was constrained by T4 memory. It used
1,201-token inputs, batches of 16 with two accumulation steps, and PyTorch
attention. The three seeds retained epochs 8, 10 and 8. Other fine-tuning budgets,
foundation models, organs and study pairs require separate evaluation.
[Fit records](../receipts/runs) · [Kaggle GPU receipt](../receipts/kaggle_ct2.json)

The local pytest fixture exercises software on synthetic counts. The reported
transfer scores come from the sealed public-data evaluation on Kaggle.
The datasets, checkpoint and dependencies retain their own terms.
[Evaluation kernel](../kaggle/k3_evaluate.py) · [Code license](../LICENSE)
