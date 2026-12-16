"""Step 4. Train a model and write standard prediction files.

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

    # Cross-dataset test, trained on PAN12 and tested on PAN12 and PJZC (overlap removed)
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
    """["max_steps=20", "encoder=distilroberta-base"] -> {"max_steps": 20, "encoder": "distilroberta-base"}"""
    overrides = {}
    for pair in pairs or []:
        key, value = pair.split("=", 1)
        overrides[key] = yaml.safe_load(value)  # YAML parsing turns "20" into 20 and "null" into None
    return overrides


def limit(convs, n, seed):
    """Stratified subsample for quick tests (keeps at least 5 positives)."""
    if not n or n >= len(convs):
        return convs
    rng = np.random.default_rng(seed)
    positives = [conv for conv in convs if conv.label == 1]
    negatives = [conv for conv in convs if conv.label == 0]
    n_pos = min(len(positives), max(5, round(n * len(positives) / len(convs))))
    sample = [positives[i] for i in rng.choice(len(positives), n_pos, replace=False)]
    sample += [negatives[i] for i in rng.choice(len(negatives), min(len(negatives), n - n_pos), replace=False)]
    return sorted(sample, key=lambda conv: conv.conv_id)


def model_subset(cfg_data, test, dataset, size, seed, model="m4"):
    """Fixed stratified test subset for the expensive LLM models. The IDs are saved so every run uses the same one."""
    path = resolve(cfg_data["paths"]["splits"]) / f"{dataset}_{model}_subset.csv"
    if path.exists():
        subset_ids = set(pd.read_csv(path).conv_id)
        return [conv for conv in test if conv.conv_id in subset_ids]
    subset = stratified_subset(test, size, seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"conv_id": [conv.conv_id for conv in subset],
                  "label": [conv.label for conv in subset]}).to_csv(path, index=False)
    return subset


def load_test_sets(args, cfg, cfg_data, train_all, val_all, out_root) -> dict:
    """Test conversations per test dataset. A test set of the other dataset loses every
    conversation that overlaps with the training data (both hold Perverted Justice chats)."""
    test_sets = {}
    for dataset in args.test_datasets or [args.dataset]:
        test = load_processed(cfg_data, dataset, "test")
        if dataset != args.dataset:
            overlap_cfg = cfg_data["cross_dataset"]
            flagged = cross_dataset_overlap(train_all + val_all, test, overlap_cfg["overlap_threshold"],
                                            overlap_cfg["min_tokens"])
            test = [conv for conv in test if conv.conv_id not in flagged]
            save_json({"train": args.dataset, "test": dataset, "removed_overlap": len(flagged),
                       "remaining": len(test)},
                      out_root / "tables" / f"cross_overlap_{args.dataset}-to-{dataset}.json")
        if args.model == "m4" and cfg.get("subset_size"):
            test = model_subset(cfg_data, test, dataset, cfg["subset_size"], cfg["seeds"][0], "m4")
        elif args.model == "m3" and cfg.get("test_subset_size"):
            test = model_subset(cfg_data, test, dataset, cfg["test_subset_size"], 0, "m3")
        if args.part:
            part, n_parts = args.part
            test = sorted(test, key=lambda conv: conv.conv_id)[part - 1::n_parts]
        test_sets[dataset] = test
    return test_sets


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, choices=["b0", "m1", "m2", "m2_noshortcut", "m3", "m4"])
    parser.add_argument("--dataset", required=True, choices=["pan12", "pjzc"], help="training dataset")
    parser.add_argument("--test-datasets", nargs="+", default=None, help="default is the training dataset")
    parser.add_argument("--regime", choices=["same", "full"], required=True)
    parser.add_argument("--rhos", nargs="+", type=float, default=None, help="default is prefix.rhos of the data config")
    parser.add_argument("--seeds", nargs="+", type=int, default=None, help="default is the seeds of the model config")
    parser.add_argument("--data-config", default="configs/data.yaml")
    parser.add_argument("--model-config", default=None)
    parser.add_argument("--set", nargs="*", default=[], help="config overrides key=value")
    parser.add_argument("--part", nargs=2, type=int, metavar=("I", "N"), default=None,
                        help="M4 only, predict part I of N of the test set (long runs can then be resumed)")
    parser.add_argument("--limit-train", type=int, default=None, help="for debugging, subsample the training data")
    parser.add_argument("--limit-eval", type=int, default=None, help="for debugging, subsample the val/test data")
    args = parser.parse_args()
    if args.part and args.model != "m4":
        parser.error("--part only works with --model m4")

    cfg_data = load_config(args.data_config)
    config_id = "m2" if args.model == "m2_noshortcut" else args.model  # M2-NS shares the M2 config
    cfg = load_config(args.model_config or f"configs/models/{config_id}.yaml")
    cfg.update(parse_overrides(args.set))
    rhos = args.rhos or cfg_data["prefix"]["rhos"]
    out_root = resolve(cfg_data["paths"]["outputs"])
    pred_dir, hparam_dir = out_root / "predictions", out_root / "hparams"
    model_root = resolve("models")

    train_all = load_processed(cfg_data, args.dataset, "train")
    val_all = load_processed(cfg_data, args.dataset, "val")
    test_sets_all = load_test_sets(args, cfg, cfg_data, train_all, val_all, out_root)

    for seed in args.seeds or cfg["seeds"]:
        set_seed(seed)
        train = limit(train_all, args.limit_train, seed)
        val = limit(val_all, args.limit_eval, seed)
        test_sets = {dataset: limit(test, args.limit_eval, seed) for dataset, test in test_sets_all.items()}

        for rho_train in ([1.0] if args.regime == "full" else rhos):
            name = run_name(args.model, args.dataset, args.dataset, args.regime, rho_train, seed)
            run_cfg = dict(cfg)
            if config_id == "m2":  # M2 reuses the encoder of the matching M1 run
                run_cfg["m1_workdir"] = str(model_root / run_name("m1", args.dataset, args.dataset, args.regime,
                                                                  rho_train, seed))

            log.info("=== %s | train rho=%.2f | seed=%d | %d train, %d val ===",
                     args.model, rho_train, seed, len(train), len(val))
            start = time.time()
            model = build_model(args.model, run_cfg, seed, str(model_root / name))
            model.fit(train, val, rho_train)
            fit_seconds = time.time() - start

            for rho in (rhos if args.regime == "full" else [rho_train]):
                # Validation rows go into the file of the training dataset, calibration is fitted on them.
                # M4 is not calibrated, so its validation set is skipped.
                val_frames = []
                if args.model != "m4":
                    score, pred = model.predict(val, rho)
                    val_frames.append(build_frame(val, rho, score, pred, model=args.model,
                                                  train_dataset=args.dataset, regime=args.regime,
                                                  rho_train=rho_train, seed=seed))
                for dataset, test in test_sets.items():
                    score, pred = model.predict(test, rho)
                    predictions = build_frame(test, rho, score, pred, model=args.model, train_dataset=args.dataset,
                                              regime=args.regime, rho_train=rho_train, seed=seed)
                    if dataset == args.dataset:
                        predictions = pd.concat(val_frames + [predictions], ignore_index=True)
                    save_predictions(predictions, pred_dir, run_name(args.model, args.dataset, dataset,
                                                                     args.regime, rho, seed))
                    test_rows = predictions[predictions.split == "test"]
                    log.info("  %s rho=%.2f, test n=%d, positives=%d, predicted positive=%d",
                             dataset, rho, len(test_rows), test_rows.y.sum(), test_rows.pred.sum())
            save_json({"model": args.model, "train_dataset": args.dataset, "regime": args.regime,
                       "rho_train": rho_train, "seed": seed, "selected": model.selected,
                       "fit_seconds": round(fit_seconds, 1), "n_train": len(train), "n_val": len(val),
                       "config": run_cfg},
                      hparam_dir / f"{name}.json")


if __name__ == "__main__":
    main()
