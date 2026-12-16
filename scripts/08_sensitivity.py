"""Step 8. Sensitivity analysis of the review policy (RQ3, Section 3.10).

Around the base case (beta = 5%, pi = 2%, kappa = 0, rho = rho* of the model,
sigma = 0), one factor is changed at a time with R = 1,000 batches per setting.
Then the full grid of all factors is run with fewer batches per cell, and
first-order and total-order variance-based indices (Equations 2.18 and 2.19) of
the relative gain of the knapsack policy over risk-only ranking are computed.
On a full factorial grid with equally likely levels both indices can be computed
exactly from the cell means.

Outputs:
  outputs/simulation/sensitivity_oat.parquet, sensitivity_grid.parquet
  outputs/tables/prescriptive/sensitivity_oat.csv       paired comparison per setting
  outputs/tables/prescriptive/sensitivity_grid.csv      relative gain per grid cell
  outputs/tables/prescriptive/sobol_indices.csv
  outputs/figures/prescriptive/tornado_<dataset>.png

Usage:
    python scripts/08_sensitivity.py                      # about 15 minutes on 2 CPU cores
    python scripts/08_sensitivity.py --oat-reps 50 --grid-reps 5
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

from groomdet.prescriptive.experiments import SCEN, compare, run_jobs  # noqa: E402
from groomdet.prescriptive.io import load_pool, rho_star  # noqa: E402
from groomdet.prescriptive.policies import knapsack, risk_only  # noqa: E402
from groomdet.utils import get_logger, load_config, resolve  # noqa: E402

log = get_logger("sensitivity")
FACTOR_LABELS = {"beta": "capacity", "pi": "prevalence", "kappa": "overhead", "rho": "prefix", "sigma": "score noise"}
GAIN_POLICIES = {"knapsack": knapsack, "risk_only": risk_only}


def sobol_full_factorial(cells: pd.DataFrame, factors: list[str], y: str) -> pd.DataFrame:
    """First-order and total-order indices from the cell means of a full factorial grid.

    first order of k = Var(E[y | k]) / Var(y)          share explained by k alone
    total order of k = E[Var(y | all factors but k)] / Var(y)   share that involves k at all
    """
    total_variance = cells[y].var(ddof=0)
    rows = []
    for factor in factors:
        first_order = cells.groupby(factor)[y].mean().var(ddof=0) / total_variance
        others = [f for f in factors if f != factor]
        total_order = cells.groupby(others)[y].var(ddof=0).mean() / total_variance
        rows.append({"factor": factor, "first_order": float(first_order), "total_order": float(total_order)})
    return pd.DataFrame(rows)


def plot_tornado(oat: pd.DataFrame, base_case: dict, dataset: str, out_dir: Path) -> None:
    """Range of the relative gain when one factor moves away from the base case, widest bar on top."""
    is_base = np.all([np.isclose(oat[factor], value) for factor, value in base_case.items()], axis=0)
    base_gain = float(oat[is_base].rel_gain.iloc[0]) * 100
    bars = []
    for factor in FACTOR_LABELS:
        at_base_otherwise = np.all([np.isclose(oat[other], base_case[other]) for other in base_case if other != factor],
                                   axis=0)
        gains = oat[at_base_otherwise].rel_gain * 100
        bars.append((FACTOR_LABELS[factor], gains.min(), gains.max()))
    bars.sort(key=lambda bar: bar[2] - bar[1])
    fig, ax = plt.subplots(figsize=(6, 3.2))
    for position, (_, lowest, highest) in enumerate(bars):
        ax.barh(position, highest - lowest, left=lowest, color="#4C72B0")
    ax.axvline(base_gain, color="black", lw=1)
    ax.set_yticks(range(len(bars)), [bar[0] for bar in bars])
    ax.set_xlabel("relative gain of knapsack over risk-only (% of TP)")
    ax.set_title(f"One factor at a time around the base case, {dataset.upper()}")
    fig.tight_layout()
    fig.savefig(out_dir / f"tornado_{dataset}.png", dpi=300)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-config", default="configs/data.yaml")
    parser.add_argument("--datasets", nargs="+", default=["pan12", "pjzc"])
    parser.add_argument("--model", default="m2")
    parser.add_argument("--base-beta", type=float, default=0.05, help="base-case capacity")
    parser.add_argument("--base-pi", type=float, default=0.02, help="base-case prevalence")
    parser.add_argument("--betas", nargs="+", type=float, default=[0.01, 0.02, 0.05, 0.10, 0.20])
    parser.add_argument("--pis", nargs="+", type=float, default=[0.005, 0.01, 0.02, 0.05, 0.10])
    parser.add_argument("--kappas", nargs="+", type=float, default=[0, 25, 50, 100], help="overhead in words")
    parser.add_argument("--rhos", nargs="+", type=float, default=[0.1, 0.3, 0.5])
    parser.add_argument("--sigmas", nargs="+", type=float, default=[0, 0.25, 0.5, 1.0], help="logit noise sd")
    parser.add_argument("--oat-reps", type=int, default=1000)
    parser.add_argument("--grid-reps", type=int, default=50, help="batches per grid cell (2,000 cells)")
    parser.add_argument("--n", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    root = resolve(load_config(args.data_config)["paths"]["outputs"])
    table_dir, figure_dir, simulation_dir = (root / "tables" / "prescriptive", root / "figures" / "prescriptive",
                                             root / "simulation")
    for folder in (table_dir, figure_dir, simulation_dir):
        folder.mkdir(parents=True, exist_ok=True)

    pools, base_case = {}, {}
    for dataset in args.datasets:
        base_rho = rho_star(root, dataset, args.model)
        base_case[dataset] = {"beta": args.base_beta, "pi": args.base_pi, "kappa": 0.0, "rho": base_rho, "sigma": 0.0}
        for rho in sorted(set(args.rhos) | {base_rho}):
            pools[dataset, rho] = load_pool(root, dataset, args.model, rho)

    # One factor at a time, every level of one factor with the others at the base case
    levels = {"beta": args.betas, "pi": args.pis, "kappa": args.kappas, "rho": args.rhos, "sigma": args.sigmas}
    oat_jobs, seen = [], set()
    for dataset in args.datasets:
        for factor, values in levels.items():
            for value in values:
                setting = dict(base_case[dataset], **{factor: float(value)})
                key = (dataset, *setting.values())
                if key in seen:  # the base case appears once per factor
                    continue
                seen.add(key)
                pool, pi0, model_seed = pools[dataset, setting["rho"]]
                oat_jobs.append((dataset, args.model, setting["rho"], model_seed, pool, pi0, setting["beta"],
                                 setting["pi"], setting["kappa"], setting["sigma"], args.oat_reps, args.n, args.seed,
                                 None))
    log.info("One factor at a time, %d settings x %d batches", len(oat_jobs), args.oat_reps)
    oat_raw = run_jobs(oat_jobs, args.workers)
    oat_raw.to_parquet(simulation_dir / "sensitivity_oat.parquet", index=False)
    oat = compare(oat_raw)
    oat.to_csv(table_dir / "sensitivity_oat.csv", index=False)
    for dataset, dataset_oat in oat.groupby("dataset"):
        plot_tornado(dataset_oat, base_case[dataset], dataset, figure_dir)

    # Full grid with only the two policies the indices need, then the variance-based indices
    grid_jobs = []
    for dataset in args.datasets:
        for beta, pi, kappa, rho, sigma in itertools.product(args.betas, args.pis, args.kappas, args.rhos,
                                                              args.sigmas):
            pool, pi0, model_seed = pools[dataset, rho]
            grid_jobs.append((dataset, args.model, rho, model_seed, pool, pi0, beta, pi, float(kappa), sigma,
                              args.grid_reps, args.n, args.seed, GAIN_POLICIES))
    log.info("Full grid, %d cells x %d batches", len(grid_jobs), args.grid_reps)
    grid_raw = run_jobs(grid_jobs, args.workers)
    grid_raw.to_parquet(simulation_dir / "sensitivity_grid.parquet", index=False)
    grid = compare(grid_raw)
    grid.to_csv(table_dir / "sensitivity_grid.csv", index=False)
    indices = []
    for dataset, cells in grid.groupby("dataset"):
        cells = cells.assign(rel_gain=cells.rel_gain.fillna(0))  # NaN when risk-only finds no TP, counted as no gain
        dataset_indices = sobol_full_factorial(cells, list(levels), "rel_gain")
        dataset_indices.insert(0, "dataset", dataset)
        dataset_indices["share_nonnegative_gain"] = float((cells.gain_mean >= 0).mean())
        indices.append(dataset_indices)
    indices = pd.concat(indices, ignore_index=True)
    indices.to_csv(table_dir / "sobol_indices.csv", index=False)
    with pd.option_context("display.width", 160):
        print(oat[SCEN + ["rel_gain", "win", "loss", "p_value"]].round(4).to_string(index=False))
        print(indices.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
