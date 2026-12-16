"""Step 4: train a model and write standard prediction files.

Two training regimes:
  same  train on prefixes of proportion rho, test on prefixes of the same rho
  full  train on full conversations (rho = 1.0), test on every prefix rho

Validation predictions are written as well, because calibration is fitted
on the validation set.

Examples:
    # BF-PSR baseline on PJZC, same-proportion regime, all rhos
    python scripts/04_train_predict.py --model b0 --dataset pjzc --regime same

    # M1 then M2 (M2 reuses the M1 encoder), trained on full conversations
    python scripts/04_train_predict.py --model m1 --dataset pjzc --regime full
    python scripts/04_train_predict.py --model m2 --dataset pjzc --regime full
    python scripts/04_train_predict.py --model m2_noshortcut --dataset pjzc --regime full

    # Cross-dataset test: train on PAN12, test on PAN12 and PJZC (overlap removed)
    python scripts/04_train_predict.py --model m2 --dataset pan12 --test-datasets pan12 pjzc --regime full

    # Zero-shot reference on the full test set (add --part 1 12 to run only part 1 of 12)
    python scripts/04_train_predict.py --model m4 --dataset pjzc --regime full

    # Quick check with small samples and config overrides
    python scripts/04_train_predict.py --model m1 --dataset pjzc --regime full \
        --limit-train 500 --limit-eval 300 --set max_steps=20 encoder=distilroberta-base
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

# Less memory fragmentation on long, variable-length batches (must be set before CUDA starts)
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

from groomdet.data.dedup import cross_dataset_overlap  # noqa: E402
from groomdet.data.io import load_processed  # noqa: E402
from groomdet.models import build_model  # noqa: E402
from groomdet.models.m4_zeroshot import stratified_subset  # noqa: E402
from groomdet.predictions import build_frame, run_name, save_predictions  # noqa: E402
from groomdet.utils import get_logger, load_config, resolve, save_json, set_seed  # noqa: E402

log = get_logger("train_predict")


def parse_overrides(pairs: list[str]) -> dict:
    out = {}
    for p in pairs or []:
        k, v = p.split("=", 1)
        out[k] = yaml.safe_load(v)
    return out


def limit(convs, n, seed):
    """Stratified subsample for quick tests (keeps at least a few positives)."""
    if not n or n >= len(convs):
        return convs
    rng = np.random.default_rng(seed)
    pos = [c for c in convs if c.label == 1]
    neg = [c for c in convs if c.label == 0]
    n_pos = min(len(pos), max(5, round(n * len(pos) / len(convs))))
    pick = [pos[i] for i in rng.choice(len(pos), n_pos, replace=False)]
    pick += [neg[i] for i in rng.choice(len(neg), min(len(neg), n - n_pos), replace=False)]
    return sorted(pick, key=lambda c: c.conv_id)


def model_subset(cfg_data, test, dataset, size, seed, model="m4"):
    """Fixed stratified test subset for the expensive LLM models. The IDs are saved so every run uses the same one."""
    path = resolve(cfg_data["paths"]["splits"]) / f"{dataset}_{model}_subset.csv"
    if path.exists():
        ids = set(pd.read_csv(path).conv_id)
        return [c for c in test if c.conv_id in ids]
    sub = stratified_subset(test, size, seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"conv_id": [c.conv_id for c in sub], "label": [c.label for c in sub]}).to_csv(path, index=False)
    return sub


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, choices=["b0", "m1", "m2", "m2_noshortcut", "m3", "m4"])
    ap.add_argument("--dataset", required=True, choices=["pan12", "pjzc"], help="training dataset")
    ap.add_argument("--test-datasets", nargs="+", default=None, help="default: the training dataset")
    ap.add_argument("--regime", choices=["same", "full"], required=True)
    ap.add_argument("--rhos", nargs="+", type=float, default=None)
    ap.add_argument("--seeds", nargs="+", type=int, default=None)
    ap.add_argument("--data-config", default="configs/data.yaml")
    ap.add_argument("--model-config", default=None)
    ap.add_argument("--set", nargs="*", default=[], help="config overrides key=value")
    ap.add_argument("--part", nargs=2, type=int, metavar=("I", "N"), default=None,
                    help="M4 only: predict part I of N of the test set (long runs can then be resumed)")
    ap.add_argument("--limit-train", type=int, default=None, help="debug: subsample training data")
    ap.add_argument("--limit-eval", type=int, default=None, help="debug: subsample val/test data")
    args = ap.parse_args()
    if args.part and args.model != "m4":
        ap.error("--part only works with --model m4")

    cfg_data = load_config(args.data_config)
    base_id = "m2" if args.model == "m2_noshortcut" else args.model
    cfg = load_config(args.model_config or f"configs/models/{base_id}.yaml")
    cfg.update(parse_overrides(args.set))
    rhos = args.rhos or cfg_data["prefix"]["rhos"]
    seeds = args.seeds or cfg.get("seeds", [42])
    test_sets = args.test_datasets or [args.dataset]
    out_root = resolve(cfg_data["paths"]["outputs"])
    pred_dir, hp_dir = out_root / "predictions", out_root / "hparams"
    model_root = resolve("models")

    train_all = load_processed(cfg_data, args.dataset, "train")
    val_all = load_processed(cfg_data, args.dataset, "val")
    tests = {}
    for ds in test_sets:
        test = load_processed(cfg_data, ds, "test")
        if ds != args.dataset:
            ref = train_all + val_all
            ccfg = cfg_data.get("cross_dataset", {})
            flagged = cross_dataset_overlap(ref, test, ccfg.get("overlap_threshold", 0.5), ccfg.get("min_tokens", 4))
            test = [c for c in test if c.conv_id not in flagged]
            save_json({"train": args.dataset, "test": ds, "removed_overlap": len(flagged), "remaining": len(test)},
                      out_root / "tables" / f"cross_overlap_{args.dataset}-to-{ds}.json")
        if args.model == "m4" and cfg.get("subset_size"):
            test = model_subset(cfg_data, test, ds, cfg["subset_size"], cfg.get("seeds", [0])[0], "m4")
        elif args.model == "m3" and cfg.get("test_subset_size"):
            test = model_subset(cfg_data, test, ds, cfg["test_subset_size"], 0, "m3")
        if args.part:
            i, n = args.part
            test = sorted(test, key=lambda c: c.conv_id)[i - 1::n]
        tests[ds] = test

    for seed in seeds:
        set_seed(seed)
        train = limit(train_all, args.limit_train, seed)
        val = limit(val_all, args.limit_eval, seed)
        tests_s = {ds: limit(t, args.limit_eval, seed) for ds, t in tests.items()}
        fit_rhos = [1.0] if args.regime == "full" else rhos

        for rho_train in fit_rhos:
            name = run_name(args.model, args.dataset, args.dataset, args.regime, rho_train, seed)
            workdir = model_root / name
            run_cfg = dict(cfg)
            m1_dir = model_root / run_name("m1", args.dataset, args.dataset, args.regime, rho_train, seed)
            if base_id == "m2":
                run_cfg["m1_workdir"] = str(m1_dir)

            log.info("=== %s | train rho=%.2f | seed=%d | %d train, %d val ===",
                     args.model, rho_train, seed, len(train), len(val))
            t0 = time.time()
            model = build_model(args.model, run_cfg, seed, str(workdir))
            model.fit(train, val, rho_train)
            fit_seconds = time.time() - t0

            eval_rhos = rhos if args.regime == "full" else [rho_train]
            for rho in eval_rhos:
                frames = []
                if args.model != "m4":
                    s, p = model.predict(val, rho)
                    frames.append(build_frame(val, rho, s, p, model=args.model, train_dataset=args.dataset,
                                              regime=args.regime, rho_train=rho_train, seed=seed))
                for ds, test in tests_s.items():
                    s, p = model.predict(test, rho)
                    df = build_frame(test, rho, s, p, model=args.model, train_dataset=args.dataset,
                                     regime=args.regime, rho_train=rho_train, seed=seed)
                    out_name = run_name(args.model, args.dataset, ds, args.regime, rho, seed)
                    if ds == args.dataset:
                        frames.append(df)
                        df = pd.concat(frames, ignore_index=True)
                    save_predictions(df, pred_dir, out_name)
                    test_df = df[df.split == "test"]
                    log.info("  %s rho=%.2f: test n=%d, positives=%d, predicted positive=%d",
                             ds, rho, len(test_df), test_df.y.sum(), test_df.pred.sum())
            save_json({"model": args.model, "train_dataset": args.dataset, "regime": args.regime,
                       "rho_train": rho_train, "seed": seed, "selected": model.selected,
                       "fit_seconds": round(fit_seconds, 1), "n_train": len(train), "n_val": len(val),
                       "config": {k: v for k, v in run_cfg.items()}},
                      hp_dir / f"{name}.json")


if __name__ == "__main__":
    main()
