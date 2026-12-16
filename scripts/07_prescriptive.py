"""Step 7: review prioritization under limited capacity (RQ2, Sections 3.9-3.11).

For every model and dataset, the calibrated probabilities at the model's earliest
acceptable prefix rho* are used. For each scenario of the grid
beta (capacity) x pi (prevalence), R batches of n conversations are drawn, all
policies of Table 3.4 are applied to the same batches, and the knapsack policy is
compared with risk-only ranking with the paired Wilcoxon signed-rank test.

Outputs:
  outputs/simulation/main.parquet                         one row per batch and policy
  outputs/tables/prescriptive/policy_summary.csv          mean, 95% CI, CVaR per policy and scenario
  outputs/tables/prescriptive/knapsack_vs_risk.csv        paired comparison per scenario
  outputs/figures/prescriptive/gain_heatmap_<dataset>.png
  outputs/figures/prescriptive/recall_by_capacity_<dataset>.png

Usage:
    python scripts/07_prescriptive.py                    # full design (3 models), about 12 minutes on 2 CPU cores
    python scripts/07_prescriptive.py --reps 50          # quick check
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

from groomdet.prescriptive.experiments import SCEN, compare, run_jobs, summarize  # noqa: E402
from groomdet.prescriptive.io import load_pool, rho_star  # noqa: E402
from groomdet.utils import get_logger, load_config, resolve  # noqa: E402

log = get_logger("prescriptive")
LABELS = {"b0": "B0", "m1": "M1", "m2": "M2", "m2_noshortcut": "M2-NS", "m3": "M3"}
POLICY_LABELS = {"knapsack": "Knapsack", "risk_only": "Risk-only", "ratio_greedy": "Ratio greedy",
                 "shortest_first": "Shortest-first", "random": "Random", "oracle": "Oracle"}


def plot_heatmaps(comparison: pd.DataFrame, out_dir: Path) -> None:
    """Relative gain per capacity x prevalence cell, one panel per model, one figure per dataset."""
    for dataset, group in comparison.groupby("dataset"):
        models = [m for m in LABELS if m in set(group.model)]
        fig, axes = plt.subplots(1, len(models), figsize=(4.2 * len(models), 3.8), squeeze=False)
        # Symmetric color scale around 0, so blue is a gain and red a loss in every panel
        vmax = max(0.01, float(np.nanmax(np.abs(group.rel_gain * 100))))
        for ax, model in zip(axes[0], models):
            gain_pct = group[group.model == model].pivot(index="beta", columns="pi", values="rel_gain") * 100
            image = ax.imshow(gain_pct.to_numpy(), cmap="RdBu", vmin=-vmax, vmax=vmax, origin="lower", aspect="auto")
            ax.set_xticks(range(gain_pct.shape[1]), [f"{pi * 100:g}%" for pi in gain_pct.columns])
            ax.set_yticks(range(gain_pct.shape[0]), [f"{beta * 100:g}%" for beta in gain_pct.index])
            for (row, col), value in np.ndenumerate(gain_pct.to_numpy()):
                ax.text(col, row, f"{value:.0f}", ha="center", va="center", fontsize=8,
                        color="white" if abs(value) > 0.6 * vmax else "black")  # white on dark cells
            rho = group[group.model == model].rho.iloc[0]
            ax.set_title(f"{LABELS[model]} (prefix {rho * 100:.0f}%)")
            ax.set_xlabel("prevalence")
            ax.set_ylabel("capacity (share of words)")
        fig.colorbar(image, ax=axes[0].tolist(), label="gain of knapsack over risk-only (% of TP)")
        fig.suptitle(f"{dataset.upper()}: relative gain in grooming conversations reviewed")
        fig.savefig(out_dir / f"gain_heatmap_{dataset}.png", dpi=300, bbox_inches="tight")
        plt.close(fig)


def plot_recall(summary: pd.DataFrame, out_dir: Path, pi: float, model: str) -> None:
    """Recall@B of every policy over capacity at one prevalence, for one model."""
    for dataset, group in summary[(np.isclose(summary.pi, pi)) & (summary.model == model)].groupby("dataset"):
        fig, ax = plt.subplots(figsize=(6, 4))
        for policy in POLICY_LABELS:
            policy_rows = group[group.policy == policy].sort_values("beta")
            ax.plot(policy_rows.beta * 100, policy_rows.recall_b, marker="o", ms=4, label=POLICY_LABELS[policy],
                    ls="--" if policy == "oracle" else "-")  # dashed: the oracle is an upper bound, not a policy
        ax.set_xscale("log")  # capacities 1-20% are spaced by factors of about 2
        capacities = sorted(group.beta.unique() * 100)
        ax.set_xticks(capacities, [f"{capacity:g}%" for capacity in capacities])
        ax.set_xlabel("capacity (share of words in the batch)")
        ax.set_ylabel("Recall@B")
        ax.set_ylim(0, 1)
        ax.set_title(f"{dataset.upper()}, {LABELS[model]}, prevalence {pi * 100:g}%")
        ax.legend(frameon=False, fontsize=8)
        fig.tight_layout()
        fig.savefig(out_dir / f"recall_by_capacity_{dataset}.png", dpi=300)
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-config", default="configs/data.yaml")
    parser.add_argument("--datasets", nargs="+", default=["pan12", "pjzc"])
    parser.add_argument("--models", nargs="+", default=["b0", "m2", "m3"], help="baseline, proposed, strongest")
    parser.add_argument("--betas", nargs="+", type=float, default=[0.01, 0.02, 0.05, 0.10, 0.20],
                        help="capacity as a share of the words in a batch")
    parser.add_argument("--pis", nargs="+", type=float, default=[0.005, 0.01, 0.02, 0.05, 0.10],
                        help="prevalence of grooming in a batch")
    parser.add_argument("--reps", type=int, default=1000, help="batches per scenario")
    parser.add_argument("--n", type=int, default=1000, help="conversations per batch")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--plot-model", default="m2")
    parser.add_argument("--part", default=None,
                        help="only simulate and save outputs/simulation/main_<part>.parquet "
                             "(run per model to split the work)")
    parser.add_argument("--merge", action="store_true",
                        help="skip the simulation and build the tables from all outputs/simulation/main*.parquet")
    args = parser.parse_args()
    root = resolve(load_config(args.data_config)["paths"]["outputs"])
    table_dir, figure_dir, simulation_dir = (root / "tables" / "prescriptive", root / "figures" / "prescriptive",
                                             root / "simulation")
    for folder in (table_dir, figure_dir, simulation_dir):
        folder.mkdir(parents=True, exist_ok=True)

    if args.merge:
        parts = sorted(simulation_dir.glob("main_*.parquet"))
        raw = pd.concat([pd.read_parquet(f) for f in parts], ignore_index=True)
        log.info("Merged %d parts with %d rows", len(parts), len(raw))
        raw.to_parquet(simulation_dir / "main.parquet", index=False)
        report(raw, table_dir, figure_dir, args.plot_model)
        return

    jobs = []
    for dataset, model in itertools.product(args.datasets, args.models):
        rho = rho_star(root, dataset, model)
        pool, pi0, model_seed = load_pool(root, dataset, model, rho)
        log.info("%s %s: prefix %.0f%%, seed %d, %d test conversations, validation prevalence %.4f",
                 dataset, model, rho * 100, model_seed, len(pool), pi0)
        for beta, pi in itertools.product(args.betas, args.pis):
            # kappa = 0 and sigma = 0 here, both are varied in 08_sensitivity.py
            jobs.append((dataset, model, rho, model_seed, pool, pi0, beta, pi, 0.0, 0.0, args.reps, args.n,
                         args.seed, None))
    raw = run_jobs(jobs, args.workers)
    if args.part:
        raw.to_parquet(simulation_dir / f"main_{args.part}.parquet", index=False)
        log.info("Saved part %s, run with --merge when all parts are done", args.part)
        return
    raw.to_parquet(simulation_dir / "main.parquet", index=False)
    report(raw, table_dir, figure_dir, args.plot_model)


def report(raw, table_dir, figure_dir, plot_model):
    """Tables and figures from the batch-level results."""
    summary = summarize(raw)
    summary.to_csv(table_dir / "policy_summary.csv", index=False)
    comparison = compare(raw)
    comparison.to_csv(table_dir / "knapsack_vs_risk.csv", index=False)
    plot_heatmaps(comparison, figure_dir)
    plot_recall(summary, figure_dir, pi=0.02, model=plot_model)  # base-case prevalence

    significant = comparison.p_value < 0.05
    log.info("Knapsack vs risk-only: %d of %d scenarios significant at 5%%, mean gain >= 0 in %.0f%%",
             int(significant.sum()), len(comparison), 100 * (comparison.gain_mean >= 0).mean())
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        print(comparison[SCEN[:5] + ["tp_knapsack", "tp_risk_only", "rel_gain", "win", "loss", "p_value"]]
              .round(4).to_string(index=False))


if __name__ == "__main__":
    main()
