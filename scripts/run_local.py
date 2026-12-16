"""Run the local (CPU) part of the pipeline around the GPU notebooks.

After a change in the PAN12 preprocessing:

  1. python scripts/run_local.py prepare
         rebuilds PAN12 (steps 01-03, new split), moves the outdated results to
         outputs/checkpoints/old_results (not tracked by git), and trains B0
  2. commit and push, upload data/processed/*.jsonl.gz, run both GPU notebooks
  3. python scripts/run_local.py finish --results results_kaggle.zip outputs_html_clean.zip
         copies the GPU results into outputs/, checks that every prediction file is
         there and belongs to the current split, and runs the evaluation

  python scripts/run_local.py check      only shows which prediction files are missing or outdated
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from groomdet.predictions import run_name  # noqa: E402
from groomdet.utils import load_config, resolve  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RHOS = [0.1, 0.3, 0.5, 1.0]
OTHER = {"pjzc": "pan12", "pan12": "pjzc"}
SVM = ["m1", "m2", "m2_noshortcut"]
SEEDS = {"b0": [42], "m1": [0, 1, 2], "m2": [0, 1, 2], "m2_noshortcut": [0, 1, 2], "m3": [0, 1], "m4": [0]}


def step(script: str, *args: str) -> None:
    print(f"\n>>> {script} {' '.join(args)}", flush=True)
    subprocess.run([sys.executable, str(ROOT / "scripts" / script), *args], cwd=ROOT, check=True)


def expected_runs():
    """Every (train, test, model, regime, rho, seed) of the study."""
    for train in ("pjzc", "pan12"):
        for model, seeds in SEEDS.items():
            svm_or_b0 = model in ["b0", *SVM]
            for seed in seeds:
                for rho in RHOS:
                    yield train, train, model, "full", rho, seed
                    if svm_or_b0:
                        yield train, OTHER[train], model, "full", rho, seed
                        yield train, train, model, "same", rho, seed


def is_outdated(train: str, test: str, model: str, regime: str) -> bool:
    """Results that change with the new PAN12 data, plus M4 (now on the full test set).

    The PJZC models of the full regime are included because the model that is tested on
    PAN12 and the model that is tested on PJZC must be the same one.
    """
    return "pan12" in (train, test) or model == "m4" or (regime == "full" and model in ["b0", *SVM])


def prepare(cfg: dict, outputs: Path, with_b0: bool) -> None:
    raw = resolve(cfg["paths"]["raw_pan12"])
    if not raw.exists():
        raise SystemExit(f"Raw PAN12 not found in {raw}, see data/README.md")
    step("01_build_dataset.py", "--dataset", "pan12")
    if not (resolve(cfg["paths"]["interim"]) / "pjzc.jsonl.gz").exists():
        step("01_build_dataset.py", "--dataset", "pjzc")
    step("02_descriptive.py", "--datasets", "pjzc", "pan12")
    step("03_split.py", "--dataset", "pan12", "--resplit")
    if not (resolve(cfg["paths"]["processed"]) / "pjzc.jsonl.gz").exists():
        step("03_split.py", "--dataset", "pjzc")          # reuses the existing PJZC split

    old = outputs / "checkpoints" / "old_results"
    moved = 0
    for train, test, model, regime, rho, seed in expected_runs():
        if not is_outdated(train, test, model, regime):
            continue
        name = run_name(model, train, test, regime, rho, seed)
        for sub, ext in (("predictions", "parquet"), ("hparams", "json")):
            src, dst = outputs / sub / f"{name}.{ext}", old / sub / f"{name}.{ext}"
            # Keep the first copy, so running "prepare" twice never replaces the original results
            if src.exists():
                dst.parent.mkdir(parents=True, exist_ok=True)
                if dst.exists():
                    src.unlink()
                else:
                    shutil.move(str(src), str(dst))
                moved += 1
    print(f"\nMoved {moved} outdated result files to {old}")

    if with_b0:
        for train in ("pan12", "pjzc"):
            step("04_train_predict.py", "--model", "b0", "--dataset", train, "--regime", "full",
                 "--test-datasets", train, OTHER[train])
        step("04_train_predict.py", "--model", "b0", "--dataset", "pan12", "--regime", "same")
    print("\nNext: commit and push, upload data/processed/pjzc.jsonl.gz and pan12.jsonl.gz to the private "
          "Kaggle Dataset and to Google Drive, then run both GPU notebooks.")


def import_results(sources: list[str], outputs: Path) -> None:
    for source in map(Path, sources):
        if not source.exists():
            raise SystemExit(f"{source} not found")
        with tempfile.TemporaryDirectory() as tmp:
            folder = source
            if source.suffix == ".zip":
                with zipfile.ZipFile(source) as z:
                    z.extractall(tmp)
                folder = Path(tmp)
            n = 0
            for sub, ext in (("predictions", "parquet"), ("hparams", "json"), ("tables", "json")):
                for f in folder.rglob(f"{sub}/*.{ext}"):
                    (outputs / sub).mkdir(parents=True, exist_ok=True)
                    shutil.copy(f, outputs / sub / f.name)
                    n += 1
            print(f"Copied {n} files from {source}")


def check(cfg: dict, outputs: Path) -> bool:
    """Every expected file must exist and contain the test conversations of the current split."""
    test_ids = {}
    for ds in OTHER:
        s = pd.read_csv(resolve(cfg["paths"]["splits"]) / f"{ds}_split.csv")
        test_ids[ds] = set(s[s.split == "test"].conv_id)
    missing, wrong, total = [], [], 0
    for train, test, model, regime, rho, seed in expected_runs():
        total += 1
        name = run_name(model, train, test, regime, rho, seed)
        path = outputs / "predictions" / f"{name}.parquet"
        if not path.exists():
            missing.append(name)
            continue
        df = pd.read_parquet(path, columns=["conv_id", "split"])
        ids = set(df[df.split == "test"].conv_id)
        # Cross-dataset tests leave out conversations that overlap with the training data
        if not (ids == test_ids[test] if train == test else ids and ids <= test_ids[test]):
            wrong.append(name)
    print(f"\n{total} prediction files expected: {total - len(missing) - len(wrong)} OK, "
          f"{len(missing)} missing, {len(wrong)} from another split or incomplete")
    for title, names in (("Missing", missing), ("Outdated or incomplete", wrong)):
        for n in names:
            print(f"  {title}: {n}")
    return not missing and not wrong


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["prepare", "finish", "check"])
    ap.add_argument("--results", nargs="+", default=[], help="finish: zip files or folders from Kaggle and Colab")
    ap.add_argument("--skip-b0", action="store_true", help="prepare: do not train B0")
    args = ap.parse_args()
    cfg = load_config("configs/data.yaml")
    outputs = resolve(cfg["paths"]["outputs"])
    if args.action == "prepare":
        prepare(cfg, outputs, not args.skip_b0)
        return
    if args.action == "finish":
        import_results(args.results, outputs)
    ok = check(cfg, outputs)
    if args.action == "finish":
        if not ok:
            raise SystemExit("The evaluation was not run, because some results are missing or outdated (list above).")
        step("05_evaluate.py")


if __name__ == "__main__":
    main()
