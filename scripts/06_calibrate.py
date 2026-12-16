"""Step 6. Calibrate the risk scores (Section 3.8).

For every in-domain, full-regime run with validation predictions, Platt scaling
and isotonic regression are fitted on the validation set. The method with the
lower 5-fold cross-validated Brier score on the validation set is kept and
applied to the test set. M4 has no validation predictions and is not calibrated.

Outputs:
  outputs/calibrated/<run>.parquet               conv_id, y, p (calibrated), w (prefix words)
  outputs/tables/prescriptive/calibration.csv    Brier and ECE on the test set, chosen method
  outputs/figures/prescriptive/reliability_<dataset>.png

Usage:
    python scripts/06_calibrate.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from groomdet.predictions import load_predictions  # noqa: E402
from groomdet.prescriptive.calibration import METHODS, brier, choose_and_fit, ece, reliability_curve  # noqa: E402
from groomdet.utils import get_logger, load_config, resolve  # noqa: E402

log = get_logger("calibrate")
KEYS = ["dataset", "model", "regime", "rho", "seed"]
LABELS = {"b0": "B0", "m1": "M1", "m2": "M2", "m2_noshortcut": "M2-NS", "m3": "M3"}


def run_file(dataset, model, regime, rho, seed) -> str:
    return f"{dataset}__{model}__{regime}__rho{int(round(rho * 100)):03d}__seed{seed}.parquet"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-config", default="configs/data.yaml")
    parser.add_argument("--plot-rho", type=float, default=0.3, help="prefix shown in the reliability diagrams")
    args = parser.parse_args()
    cfg = load_config(args.data_config)
    root = resolve(cfg["paths"]["outputs"])
    table_dir, figure_dir, calibrated_dir = (root / "tables" / "prescriptive", root / "figures" / "prescriptive",
                                             root / "calibrated")
    for folder in (table_dir, figure_dir, calibrated_dir):
        folder.mkdir(parents=True, exist_ok=True)

    predictions = load_predictions(root / "predictions", split=None)
    predictions = predictions[(predictions.train_dataset == predictions.dataset) & (predictions.regime == "full")]
    rows, reliability_input = [], {}
    for key, run in predictions.groupby(KEYS):
        val, test = run[run.split == "val"], run[run.split == "test"]
        if val.empty or val.y.nunique() < 2:
            continue  # M4 has no validation predictions
        dataset, model, regime, rho, seed = key
        method, calibrator, cv_brier_of = choose_and_fit(val.score.to_numpy(), val.y.to_numpy(), seed=0)
        y_test = test.y.to_numpy()
        row = dict(zip(KEYS, key), n_val=len(val), n_test=len(test), pi_val=float(val.y.mean()),
                   method=method, **{f"cv_brier_{name}": cv_brier_of[name] for name in METHODS})
        # Raw scores only have a Brier score and ECE when they are probabilities (not SVM margins)
        is_probability = test.score.min() >= 0 and test.score.max() <= 1
        row["brier_raw"] = brier(test.score, y_test) if is_probability else np.nan
        row["ece_raw"] = ece(test.score, y_test) if is_probability else np.nan
        for name in METHODS:  # both methods on the test set, for the report
            p_method = METHODS[name]().fit(val.score.to_numpy(), val.y.to_numpy()).predict(test.score.to_numpy())
            row[f"brier_{name}"], row[f"ece_{name}"] = brier(p_method, y_test), ece(p_method, y_test)
        p_test = calibrator.predict(test.score.to_numpy())
        row["brier"], row["ece"] = brier(p_test, y_test), ece(p_test, y_test)
        rows.append(row)
        pd.DataFrame({"conv_id": test.conv_id.to_numpy(), "y": y_test, "p": p_test,
                      "w": test.w_rho.to_numpy()}).to_parquet(calibrated_dir / run_file(*key), index=False)
        with open(calibrated_dir / (run_file(*key)[:-len(".parquet")] + ".json"), "w") as f:
            json.dump({"method": method, "pi_val": row["pi_val"]}, f)  # pi_val is needed for Equation 2.12
        if np.isclose(rho, args.plot_rho):
            # Groups come sorted by seed, so setdefault keeps the smallest seed
            reliability_input.setdefault(dataset, {}).setdefault(model, (p_test, y_test))
    calibration = pd.DataFrame(rows).sort_values(KEYS)
    calibration.to_csv(table_dir / "calibration.csv", index=False)

    for dataset, per_model in reliability_input.items():
        fig, ax = plt.subplots(figsize=(5, 5))
        ax.plot([0, 1], [0, 1], color="0.6", lw=1, ls="--", label="perfect calibration")
        for model in [m for m in LABELS if m in per_model and m != "m2_noshortcut"]:
            curve = reliability_curve(*per_model[model])
            ax.plot(curve[:, 0], curve[:, 1], marker="o", ms=4, label=LABELS[model])
        ax.set_xlabel("mean calibrated probability")
        ax.set_ylabel("observed share of grooming conversations")
        ax.set_title(f"{dataset.upper()}, prefix {int(args.plot_rho * 100)}%")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(figure_dir / f"reliability_{dataset}.png", dpi=300)
        plt.close(fig)

    summary = calibration.groupby(["dataset", "model", "rho"]).agg(
        method=("method", lambda methods: "/".join(sorted(set(methods)))), brier=("brier", "mean"),
        ece=("ece", "mean"), brier_raw=("brier_raw", "mean")).reset_index()
    with pd.option_context("display.width", 160):
        print(summary.round(4).to_string(index=False))
    log.info("Calibrated %d runs, tables in %s", len(calibration), table_dir)


if __name__ == "__main__":
    main()
