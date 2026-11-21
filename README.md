# Early Detection of Online Grooming Conversations

Code for the research proposal *Early Detection of Online Grooming Conversations
in Chat Logs and Optimization of Moderator Review Prioritization under
Uncertainty* (Group 21, Data Science Program, BINUS).

This repository currently covers the **descriptive layer** (Section 3.5) and
the **predictive layer** (Sections 3.6-3.7, 3.11). Calibration, the knapsack
model, and the simulation (Sections 3.8-3.10) read the prediction files that
this code writes.

## Layout

```
configs/            data.yaml (paths, splits, rhos), models/*.yaml (Table 3.3)
src/groomdet/
  data/             loaders, preprocessing, dedup, splits (3.3, 3.4)
  prefix.py         prefixes and review cost w_i(rho) (3.6)
  descriptive.py    analyses (i)-(iv) of Table 3.2 (3.5)
  features/         behavioral features, memory-based input selection
  models/           b0 BF-PSR, m1 contrastive+SVM, m2 hybrid, m3 LLaMA, m4 zero-shot (3.7)
  evaluation/       metrics, bootstrap CI, McNemar, early detection / rho* (3.11)
  predictions.py    standard prediction file format
scripts/            01 build -> 02 descriptive -> 03 split -> 04 train/predict -> 05 evaluate
tests/              unit tests, tiny offline models for smoke tests
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
nbstripout --install          # keeps notebook outputs (raw chat text) out of git
```

Put the raw data in `data/raw/` as described in `data/README.md`. Data,
checkpoints, and predictions are never committed.

## Pipeline

```bash
# 1. Common schema, normalization, role tokens, deduplication
python scripts/01_build_dataset.py --dataset pjzc
python scripts/01_build_dataset.py --dataset pan12

# 2. Descriptive analysis. Use length_filter_candidates.csv to choose
#    min_messages in configs/data.yaml
python scripts/02_descriptive.py --datasets pjzc pan12

# 3. Length filter, splits, prefix table (commit data/splits/*.csv afterwards
#    so both members use the same split)
python scripts/03_split.py --dataset pjzc
python scripts/03_split.py --dataset pan12

# 4. Models. Run M1 before M2 (M2 reuses the M1 encoder of the same run)
for regime in same full; do
  python scripts/04_train_predict.py --model b0 --dataset pjzc --regime $regime
  python scripts/04_train_predict.py --model m1 --dataset pjzc --regime $regime
  python scripts/04_train_predict.py --model m2 --dataset pjzc --regime $regime
  python scripts/04_train_predict.py --model m2_noshortcut --dataset pjzc --regime $regime
  python scripts/04_train_predict.py --model m3 --dataset pjzc --regime $regime
done
python scripts/04_train_predict.py --model m4 --dataset pjzc --regime full
# Cross-dataset generalization (shared PJ transcripts are removed first)
python scripts/04_train_predict.py --model m2 --dataset pan12 --test-datasets pan12 pjzc --regime full
python scripts/04_train_predict.py --model m2 --dataset pjzc --test-datasets pjzc pan12 --regime full

# 5. Metrics with bootstrap CIs, rho* and H1, McNemar, shortcut check, cross-dataset
python scripts/05_evaluate.py
```

Regimes (Section 3.6): `same` trains on prefixes of the same proportion as
the test data, and `full` trains on full conversations and tests on prefixes.
Seeds come from the model config (3 seeds for M1, M2, and M3).

M1, M3, and M4 need a GPU. `notebooks/kaggle_gpu_runs.ipynb` runs them on
Kaggle (GPU T4 x2) and packages the prediction files; setup steps are in the
notebook itself. Evaluation then runs locally. `meta-llama/Llama-3.2-1B` is gated, so
accept its license and run `huggingface-cli login` first.

## Prediction file format

Every run writes `outputs/predictions/<run>.parquet` with one row per
conversation and the columns below. Later steps only use this format.

| column | meaning |
|---|---|
| conv_id, dataset, train_dataset, split | conversation and where it comes from (val and test) |
| y | true label (1 = grooming) |
| score | model score (higher = more likely grooming), uncalibrated |
| pred | the model's own 0/1 decision |
| model, regime, rho, rho_train, seed | run settings |
| w_rho | words in the observed prefix (review cost, Eq. 3.4) |
| n_messages_prefix, n_participants_full | used for the two-person subset |

## Quick offline test

```bash
python scripts/make_synthetic_data.py
python tests/make_tiny_models.py
for d in pjzc pan12; do
  python scripts/01_build_dataset.py --dataset $d --config configs/data_synthetic.yaml
  python scripts/03_split.py --dataset $d --config configs/data_synthetic.yaml
done
python scripts/04_train_predict.py --model b0 --dataset pjzc --regime full --data-config configs/data_synthetic.yaml
python scripts/04_train_predict.py --model m1 --dataset pjzc --regime full --data-config configs/data_synthetic.yaml \
  --seeds 0 --set encoder=models/tiny/roberta max_steps=15 batch_size=16
python scripts/05_evaluate.py --data-config configs/data_synthetic.yaml --n-boot 100
pytest
```

## Notes on choices made in the code

* **B0** re-implements the public BF-PSR code (PSR++ weights, behavioral
  features, `MLPClassifier(max_iter=600)`) on the common schema so it runs on
  any prefix of both datasets. The lexicon features of the original
  (Depeche, NRC, sexual-topic words, emoticons, spelling) are optional
  (`lexicon_dir` in `configs/models/b0.yaml`).
* **Duplicates** with conflicting labels are dropped. On PJZC these are
  1-message conversations such as greetings, which the length filter would
  remove anyway.
* **Message order** uses time stamps with a running clock, so conversations
  that pass midnight keep their order.
* **Author names typed inside messages** are also replaced with role tokens,
  so names like "decoy" cannot leak the label.

## Ethics

The datasets contain sexually explicit conversations. Keep them on
access-controlled storage, never commit or upload them, and report only
aggregated statistics (Section 3.12). The models support human moderators and
do not make decisions automatically.
