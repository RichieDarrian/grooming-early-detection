"""Step 5: evaluate all prediction files (Sections 3.7 and 3.11, Table 3.5).

Outputs in outputs/tables/predictive/:
  metrics_per_run.csv     every (model, dataset, regime, rho, seed) with bootstrap 95% CIs
  metrics_summary.csv     mean and standard deviation over seeds
  early_detection.csv     F1(rho)/F1(100%), rho*, H1 check (in-domain only)
  two_person_subset.csv   metrics on two-person conversations only (shortcut check)
  shortcut_check.csv      M2 vs M2 without start time / participants, all vs two-person
  mcnemar.csv             pairwise McNemar tests on recall
  cross_dataset.csv       train on one dataset, test on the other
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
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from groomdet.evaluation.early import early_detection_table  # noqa: E402
from groomdet.evaluation.metrics import METRICS, compute_metrics  # noqa: E402
from groomdet.evaluation.stats import bootstrap_ci, mcnemar_recall  # noqa: E402
from groomdet.predictions import load_predictions  # noqa: E402
from groomdet.utils import get_logger, load_config, resolve  # noqa: E402

log = get_logger("evaluate")
RUN_KEYS = ["train_dataset", "dataset", "model", "regime", "rho", "seed"]
GROUP_KEYS = ["train_dataset", "dataset", "model", "regime", "rho"]


def per_run(df: pd.DataFrame, n_boot: int, with_ci: bool = True) -> pd.DataFrame:
    rows = []
    for key, g in df.groupby(RUN_KEYS):
        row = dict(zip(RUN_KEYS, key))
        row.update(compute_metrics(g.y, g.pred, g.score))
        if with_ci and n_boot > 0 and 0 < g.y.sum() < len(g):
            for m, (lo, hi) in bootstrap_ci(g.y, g.pred, g.score, n_boot=n_boot, seed=int(key[-1])).items():
                row[f"{m}_lo"], row[f"{m}_hi"] = lo, hi
        rows.append(row)
    return pd.DataFrame(rows)


def summarize(runs: pd.DataFrame) -> pd.DataFrame:
    agg = runs.groupby(GROUP_KEYS).agg(
        n_seeds=("seed", "nunique"), n=("n", "first"), positives=("positives", "first"),
        **{f"{m}_mean": (m, "mean") for m in METRICS},
        **{f"{m}_sd": (m, "std") for m in METRICS},
    ).reset_index()
    return agg


def mcnemar_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for key, g in df.groupby(["train_dataset", "dataset", "regime", "rho"]):
        # One seed per model: the smallest seed of each model
        firsts = {m: gm[gm.seed == gm.seed.min()] for m, gm in g.groupby("model")}
        for a, b in itertools.combinations(sorted(firsts), 2):
            res = mcnemar_recall(firsts[a], firsts[b])
            rows.append({**dict(zip(["train_dataset", "dataset", "regime", "rho"], key)),
                         "model_a": a, "model_b": b, **res})
    return pd.DataFrame(rows)


def plot_f1(summary: pd.DataFrame, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    indomain = summary[summary.train_dataset == summary.dataset]
    for (ds, regime), g in indomain.groupby(["dataset", "regime"]):
        fig, ax = plt.subplots(figsize=(6, 4))
        for model, gm in g.groupby("model"):
            gm = gm.sort_values("rho")
            ax.errorbar(gm.rho * 100, gm.f1_mean, yerr=gm.f1_sd.fillna(0), marker="o", capsize=3, label=model)
        ax.set_xlabel("observed prefix (% of messages)")
        ax.set_ylabel("F1 (test)")
        ax.set_xticks([10, 30, 50, 100])
        ax.set_ylim(0, 1)
        ax.set_title(f"{ds.upper()}, {regime} regime")
        ax.grid(alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(out_dir / f"f1_by_rho_{ds}_{regime}.png", dpi=300)
        plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-config", default="configs/data.yaml")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--h1-threshold", type=float, default=0.9)
    args = ap.parse_args()
    cfg = load_config(args.data_config)
    root = resolve(cfg["paths"]["outputs"])
    out_t, out_f = root / "tables" / "predictive", root / "figures" / "predictive"
    out_t.mkdir(parents=True, exist_ok=True)

    df = load_predictions(root / "predictions", split="test")
    if df.empty:
        raise SystemExit("No test predictions found. Run scripts/04_train_predict.py first.")
    log.info("Loaded %d test predictions from %d runs", len(df), df.groupby(RUN_KEYS).ngroups)

    runs = per_run(df, args.n_boot)
    runs.to_csv(out_t / "metrics_per_run.csv", index=False)
    summary = summarize(runs)
    summary.to_csv(out_t / "metrics_summary.csv", index=False)

    indomain = summary[summary.train_dataset == summary.dataset]
    early = early_detection_table(indomain, args.h1_threshold)
    early.to_csv(out_t / "early_detection.csv", index=False)

    two = df[df.n_participants_full == 2]
    two_sum = summarize(per_run(two, 0, with_ci=False)) if len(two) else pd.DataFrame()
    two_sum.to_csv(out_t / "two_person_subset.csv", index=False)

    sc_models = ["m2", "m2_noshortcut"]
    if len(two_sum):
        sc = summary[summary.model.isin(sc_models)].merge(
            two_sum[GROUP_KEYS + ["f1_mean", "pr_auc_mean"]], on=GROUP_KEYS, how="left",
            suffixes=("", "_two_person"))
        sc[GROUP_KEYS + ["f1_mean", "pr_auc_mean", "f1_mean_two_person", "pr_auc_mean_two_person"]].to_csv(
            out_t / "shortcut_check.csv", index=False)

    mcnemar_table(df).to_csv(out_t / "mcnemar.csv", index=False)
    summary[summary.train_dataset != summary.dataset].to_csv(out_t / "cross_dataset.csv", index=False)
    plot_f1(summary, out_f)

    with pd.option_context("display.width", 160, "display.max_columns", 20):
        cols = GROUP_KEYS + ["n_seeds", "f1_mean", "f0.5_mean", "pr_auc_mean"]
        print(summary[cols].round(3).to_string(index=False))
        if len(early):
            print("\nEarly detection (H1):")
            print(early[[c for c in early.columns if not c.startswith("ratio")]].round(3).to_string(index=False))
    log.info("Tables in %s", out_t)


if __name__ == "__main__":
    main()
