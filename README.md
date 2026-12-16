# Early Detection of Online Grooming Conversations

Code for the study *Early Detection of Online Grooming Conversations in Chat
Logs and Optimization of Moderator Review Prioritization under Uncertainty*
(Group 21, Data Science Program, BINUS University).

The repository covers the **descriptive analysis**, the **predictive
models**, and the **prescriptive layer** (calibration, review prioritization
with a 0-1 knapsack model, and the Monte Carlo simulation). Every model writes
its scores in one standard prediction file format, so calibration, the
knapsack model, and the simulation can read them without knowing which model
produced them.

## Layout

```
configs/            data.yaml (paths, splits, rhos), models/*.yaml (model settings)
src/groomdet/
  data/             loaders, preprocessing, deduplication, splits
  prefix.py         conversation prefixes and their word count (review cost)
  descriptive.py    label distribution, length, participants, distinctive terms
  features/         behavioral features, memory-based input selection
  models/           b0 BF-PSR, m1 contrastive+SVM, m2 hybrid, m3 LLaMA, m4 zero-shot
  evaluation/       metrics, bootstrap CI, McNemar test, earliest acceptable prefix
  prescriptive/     calibration, review policies, simulation of review batches
  predictions.py    standard prediction file format
scripts/            01 build -> 02 descriptive -> 03 split -> 04 train/predict -> 05 evaluate
                    -> 06 calibrate -> 07 prescriptive -> 08 sensitivity
tests/              unit tests, tiny offline models for smoke tests
notebooks/          kaggle_gpu_runs.ipynb (M1, M2) and colab_gpu_runs.ipynb (M3, M4)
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

# 5. Metrics with bootstrap CIs, earliest acceptable prefix rho*, McNemar,
#    shortcut check, cross-dataset results, all models on the M4 subset
python scripts/05_evaluate.py

# 6. Calibration (Platt or isotonic, chosen by cross-validated Brier score
#    on the validation set) -> outputs/calibrated/
python scripts/06_calibrate.py

# 7. Review policies under limited capacity, comparing the exact knapsack (dynamic programming, with CBC
#    through PuLP as fallback) with risk-only, ratio greedy, shortest-first, random, and oracle, on
#    1,000 batches per capacity-prevalence scenario (about 12 minutes on 2 cores)
python scripts/07_prescriptive.py

# 8. Sensitivity analysis, one factor at a time and the full grid with
#    first-order and total-order variance-based indices (about 15 minutes)
python scripts/08_sensitivity.py
```

Of the two regimes, `same` trains on prefixes of the same proportion as
the test data, and `full` trains on full conversations and tests on prefixes.
Seeds come from the model config. M1 and M2 use 3 seeds. M3 was run with 2
seeds because one training run took about 11 hours on a T4 GPU.

M1, M3, and M4 need a GPU. `notebooks/kaggle_gpu_runs.ipynb` runs M1 and M2 on
Kaggle (GPU T4 x2) and `notebooks/colab_gpu_runs.ipynb` runs M3 and M4 on Colab
(A100). Setup steps are in the notebooks. Evaluation then runs locally. `meta-llama/Llama-3.2-1B` is
gated, so accept its license and run `huggingface-cli login` first.

### Retraining after a change in the PAN12 preprocessing

```bash
python scripts/run_local.py prepare    # rebuild PAN12, new split, archive old results, train B0
# commit and push, upload data/processed/*.jsonl.gz, run both GPU notebooks
python scripts/run_local.py finish --results results_kaggle.zip <zip or folder from Drive>
```

`finish` runs the evaluation only when all prediction files are there and belong
to the current split. `python scripts/run_local.py check` lists what is missing.

## Continuing this research

* **Settings live in the configs.** Every model setting is in `configs/models/<model>.yaml` and every data
  setting in `configs/data.yaml`. The model code reads them from there,
  with no second set of defaults, so a changed value is never silently overruled. Try a value without editing a file with `--set key=value`.
* **Adding a model.** Subclass `BaseModel` (`src/groomdet/models/base.py`). Its `fit` tunes on the validation
  set with PR-AUC, and `predict` returns a score and a 0/1 decision per conversation. Register it in
  `build_model` and add `configs/models/<id>.yaml`. Because it writes the standard prediction file, the
  evaluation, calibration, and simulation steps work for it unchanged.
* **Adding a review policy.** Write a function `policy(p, cost, budget, rng)` that returns a boolean
  selection and add it to `POLICIES` in `src/groomdet/prescriptive/policies.py`. `07_prescriptive.py`
  then simulates it on the same batches as the others.
* **After a change in the data**, follow the steps at the top of `scripts/run_local.py`, and set a new
  `RUN_TAG` in both GPU notebooks so old and new results are never mixed.
* **Before a commit**, run `pytest` and the quick offline test below. Changes that should not alter
  results can be checked by comparing the prediction files before and after.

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
| w_rho | words in the observed prefix (review cost) |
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
python scripts/06_calibrate.py --data-config configs/data_synthetic.yaml
python scripts/07_prescriptive.py --data-config configs/data_synthetic.yaml --datasets pjzc --models b0 m1 --reps 20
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
* **HTML entities** such as `&apos;` and `&lt;` are turned back into characters
  for the datasets listed in `unescape_html` (`configs/data.yaml`), now PAN12.
* **Author names typed inside messages** are also replaced with role tokens,
  so names like "decoy" cannot leak the label.

## Ethics

The datasets contain sexually explicit conversations. Keep them on
access-controlled storage, never commit or upload them, and report only
aggregated statistics. The models support human moderators and
do not make decisions automatically.
