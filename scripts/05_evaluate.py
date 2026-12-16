"""Step 5. Evaluate all prediction files.

Outputs in outputs/tables/predictive/:
  metrics_per_run.csv     every (model, dataset, regime, rho, seed) with bootstrap 95% CIs
  metrics_summary.csv     mean and standard deviation over seeds
  early_detection.csv     F1(rho)/F1(100%), rho*, criterion check (in-domain only)
  two_person_subset.csv   metrics on two-person conversations only (shortcut check)
  shortcut_check.csv      M2 vs M2 without start time / participants, all vs two-person
  mcnemar.csv             pairwise McNemar tests on recall
  cross_dataset.csv       train on one dataset, test on the other
  m4_subset.csv           all models on the same test conversations as M4 (fair comparison)
and figures in outputs/figures/predictive/f1_by_rho_<dataset>_<regime>.png

Usage:
    python scripts/05_evaluate.py
    python scripts/05_evaluate.py --n-boot 200      # faster while iterating
"""

from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from groomdet.evaluation.early import early_detection_table  # noqa: E402
from groomdet.evaluation.metrics import METRICS, compute_metrics  # noqa: E402
from groomdet.evaluation.stats import bootstrap_ci, mcnemar_recall  # noqa: E402
from groomdet.evaluation.subset import subset_table  # noqa: E402
from groomdet.predictions import load_predictions  # noqa: E402
from groomdet.utils import get_logger, load_config, resolve  # noqa: E402

log = get_logger("evaluate")
RUN_KEYS = ["train_dataset", "dataset", "model", "regime", "rho", "seed"]
GROUP_KEYS = ["train_dataset", "dataset", "model", "regime", "rho"]


def per_run(predictions: pd.DataFrame, n_boot: int, with_ci: bool = True) -> pd.DataFrame:
    """Metrics of every run, with bootstrap 95% CIs when the run has both classes."""
    rows = []
    for key, run in predictions.groupby(RUN_KEYS):
        row = dict(zip(RUN_KEYS, key))
        row.update(compute_metrics(run.y, run.pred, run.score))
        if with_ci and n_boot > 0 and 0 < run.y.sum() < len(run):
            seed = int(key[-1])  # the run's seed, so each run gets its own resamples
            for metric, (lower, upper) in bootstrap_ci(run.y, run.pred, run.score, n_boot=n_boot, seed=seed).items():
                row[f"{metric}_lo"], row[f"{metric}_hi"] = lower, upper
        rows.append(row)
    return pd.DataFrame(rows)


def summarize(runs: pd.DataFrame) -> pd.DataFrame:
    """Mean and standard deviation of every metric over seeds."""
    return runs.groupby(GROUP_KEYS).agg(
        n_seeds=("seed", "nunique"), n=("n", "first"), positives=("positives", "first"),
        **{f"{metric}_mean": (metric, "mean") for metric in METRICS},
        **{f"{metric}_sd": (metric, "std") for metric in METRICS},
    ).reset_index()


def mcnemar_table(predictions: pd.DataFrame) -> pd.DataFrame:
    """McNemar test on recall for every pair of models tested on the same conversations."""
    keys = ["train_dataset", "dataset", "regime", "rho"]
    rows = []
    for key, group in predictions.groupby(keys):
        # One run per model, the one with the smallest seed
        first_run = {model: runs[runs.seed == runs.seed.min()] for model, runs in group.groupby("model")}
        for model_a, model_b in itertools.combinations(sorted(first_run), 2):
            rows.append({**dict(zip(keys, key)), "model_a": model_a, "model_b": model_b,
                         **mcnemar_recall(first_run[model_a], first_run[model_b])})
    return pd.DataFrame(rows)


def plot_f1(summary: pd.DataFrame, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    in_domain = summary[summary.train_dataset == summary.dataset]
    for (dataset, regime), group in in_domain.groupby(["dataset", "regime"]):
        fig, ax = plt.subplots(figsize=(6, 4))
        for model, model_rows in group.groupby("model"):
            model_rows = model_rows.sort_values("rho")
            ax.errorbar(model_rows.rho * 100, model_rows.f1_mean, yerr=model_rows.f1_sd.fillna(0), marker="o",
                        capsize=3, label=model)  # error bar = SD over seeds (0 for single-seed models)
        ax.set_xlabel("observed prefix (% of messages)")
        ax.set_ylabel("F1 (test)")
        ax.set_xticks([10, 30, 50, 100])
        ax.set_ylim(0, 1)
        ax.set_title(f"{dataset.upper()}, {regime} regime")
        ax.grid(alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(out_dir / f"f1_by_rho_{dataset}_{regime}.png", dpi=300)
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-config", default="configs/data.yaml")
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--h1-threshold", type=float, default=0.9, help="F1 ratio an early prefix must reach")
    args = parser.parse_args()
    cfg = load_config(args.data_config)
    root = resolve(cfg["paths"]["outputs"])
    table_dir, figure_dir = root / "tables" / "predictive", root / "figures" / "predictive"
    table_dir.mkdir(parents=True, exist_ok=True)

    predictions = load_predictions(root / "predictions", split="test")
    if predictions.empty:
        raise SystemExit("No test predictions found. Run scripts/04_train_predict.py first.")
    log.info("Loaded %d test predictions from %d runs", len(predictions), predictions.groupby(RUN_KEYS).ngroups)

    runs = per_run(predictions, args.n_boot)
    runs.to_csv(table_dir / "metrics_per_run.csv", index=False)
    summary = summarize(runs)
    summary.to_csv(table_dir / "metrics_summary.csv", index=False)

    in_domain = summary[summary.train_dataset == summary.dataset]
    early = early_detection_table(in_domain, args.h1_threshold)
    early.to_csv(table_dir / "early_detection.csv", index=False)

    # Shortcut check. In PJZC no grooming conversation has 3+ participants, so M2 and M2-NS are
    # also compared on two-person conversations only, where the participant count carries no signal
    two_person = predictions[predictions.n_participants_full == 2]
    two_person_summary = summarize(per_run(two_person, 0, with_ci=False)) if len(two_person) else pd.DataFrame()
    two_person_summary.to_csv(table_dir / "two_person_subset.csv", index=False)
    if len(two_person_summary):
        shortcut = summary[summary.model.isin(["m2", "m2_noshortcut"])].merge(
            two_person_summary[GROUP_KEYS + ["f1_mean", "pr_auc_mean"]], on=GROUP_KEYS, how="left",
            suffixes=("", "_two_person"))
        shortcut[GROUP_KEYS + ["f1_mean", "pr_auc_mean", "f1_mean_two_person", "pr_auc_mean_two_person"]].to_csv(
            table_dir / "shortcut_check.csv", index=False)

    mcnemar_table(predictions).to_csv(table_dir / "mcnemar.csv", index=False)
    summary[summary.train_dataset != summary.dataset].to_csv(table_dir / "cross_dataset.csv", index=False)
    subset_table(predictions).to_csv(table_dir / "m4_subset.csv", index=False)
    plot_f1(summary, figure_dir)

    with pd.option_context("display.width", 160, "display.max_columns", 20):
        print(summary[GROUP_KEYS + ["n_seeds", "f1_mean", "f0.5_mean", "pr_auc_mean"]].round(3).to_string(index=False))
        if len(early):
            print("\nEarly detection:")
            print(early[[col for col in early.columns if not col.startswith("ratio")]].round(3).to_string(index=False))
    log.info("Tables in %s", table_dir)


if __name__ == "__main__":
    main()
