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
SVM_MODELS = ["m1", "m2", "m2_noshortcut"]
# Seeds of the study. M3 ran with two seeds (not the three of m3.yaml) because of GPU time.
SEEDS = {"b0": [42], "m1": [0, 1, 2], "m2": [0, 1, 2], "m2_noshortcut": [0, 1, 2], "m3": [0, 1], "m4": [0]}


def step(script: str, *args: str) -> None:
    """Run one pipeline script and stop at the first error."""
    print(f"\n>>> {script} {' '.join(args)}", flush=True)
    subprocess.run([sys.executable, str(ROOT / "scripts" / script), *args], cwd=ROOT, check=True)


def expected_runs():
    """Every (train, test, model, regime, rho, seed) of the study. B0 and the SVM models also
    run the "same" regime and the cross-dataset test. M3 and M4 only run the in-domain full regime."""
    for train in ("pjzc", "pan12"):
        for model, seeds in SEEDS.items():
            for seed in seeds:
                for rho in RHOS:
                    yield train, train, model, "full", rho, seed
                    if model in ["b0", *SVM_MODELS]:
                        yield train, OTHER[train], model, "full", rho, seed
                        yield train, train, model, "same", rho, seed


def is_outdated(train: str, test: str, model: str, regime: str) -> bool:
    """Results that change with the new PAN12 data, plus M4 (now on the full test set).

    The PJZC models of the full regime are included because the model that is tested on
    PAN12 and the model that is tested on PJZC must be the same one.
    """
    return "pan12" in (train, test) or model == "m4" or (regime == "full" and model in ["b0", *SVM_MODELS])


def prepare(cfg: dict, outputs: Path, with_b0: bool) -> None:
    """Rebuild PAN12, set the outdated results aside, and train B0 (CPU)."""
    raw_pan12 = resolve(cfg["paths"]["raw_pan12"])
    if not raw_pan12.exists():
        raise SystemExit(f"Raw PAN12 not found in {raw_pan12}, see data/README.md")
    step("01_build_dataset.py", "--dataset", "pan12")
    if not (resolve(cfg["paths"]["interim"]) / "pjzc.jsonl.gz").exists():
        step("01_build_dataset.py", "--dataset", "pjzc")
    step("02_descriptive.py", "--datasets", "pjzc", "pan12")
    step("03_split.py", "--dataset", "pan12", "--resplit")
    if not (resolve(cfg["paths"]["processed"]) / "pjzc.jsonl.gz").exists():
        step("03_split.py", "--dataset", "pjzc")          # reuses the existing PJZC split

    old_dir = outputs / "checkpoints" / "old_results"
    n_moved = 0
    for train, test, model, regime, rho, seed in expected_runs():
        if not is_outdated(train, test, model, regime):
            continue
        name = run_name(model, train, test, regime, rho, seed)
        for folder, extension in (("predictions", "parquet"), ("hparams", "json")):
            current, old = outputs / folder / f"{name}.{extension}", old_dir / folder / f"{name}.{extension}"
            # Keep the first copy, so running "prepare" twice never replaces the original results
            if current.exists():
                old.parent.mkdir(parents=True, exist_ok=True)
                if old.exists():
                    current.unlink()
                else:
                    shutil.move(str(current), str(old))
                n_moved += 1
    print(f"\nMoved {n_moved} outdated result files to {old_dir}")

    if with_b0:
        for train in ("pan12", "pjzc"):
            step("04_train_predict.py", "--model", "b0", "--dataset", train, "--regime", "full",
                 "--test-datasets", train, OTHER[train])
        step("04_train_predict.py", "--model", "b0", "--dataset", "pan12", "--regime", "same")
    print("\nNext, commit and push, upload data/processed/pjzc.jsonl.gz and pan12.jsonl.gz to the private "
          "Kaggle Dataset and to Google Drive, then run both GPU notebooks.")


def import_results(sources: list[str], outputs: Path) -> None:
    """Copy predictions, hyperparameters, and overlap reports from the GPU result zips or folders."""
    for source in map(Path, sources):
        if not source.exists():
            raise SystemExit(f"{source} not found")
        with tempfile.TemporaryDirectory() as tmp:
            folder = source
            if source.suffix == ".zip":
                with zipfile.ZipFile(source) as archive:
                    archive.extractall(tmp)
                folder = Path(tmp)
            n_copied = 0
            for subfolder, extension in (("predictions", "parquet"), ("hparams", "json"), ("tables", "json")):
                for file in folder.rglob(f"{subfolder}/*.{extension}"):
                    (outputs / subfolder).mkdir(parents=True, exist_ok=True)
                    shutil.copy(file, outputs / subfolder / file.name)
                    n_copied += 1
            print(f"Copied {n_copied} files from {source}")


def check(cfg: dict, outputs: Path) -> bool:
    """Every expected file must exist and contain the test conversations of the current split."""
    test_ids = {}
    for dataset in OTHER:
        split_table = pd.read_csv(resolve(cfg["paths"]["splits"]) / f"{dataset}_split.csv")
        test_ids[dataset] = set(split_table[split_table.split == "test"].conv_id)
    missing, wrong, n_expected = [], [], 0
    for train, test, model, regime, rho, seed in expected_runs():
        n_expected += 1
        name = run_name(model, train, test, regime, rho, seed)
        path = outputs / "predictions" / f"{name}.parquet"
        if not path.exists():
            missing.append(name)
            continue
        predictions = pd.read_parquet(path, columns=["conv_id", "split"])
        file_test_ids = set(predictions[predictions.split == "test"].conv_id)
        # Cross-dataset tests leave out conversations that overlap with the training data
        if not (file_test_ids == test_ids[test] if train == test
                else file_test_ids and file_test_ids <= test_ids[test]):
            wrong.append(name)
    print(f"\n{n_expected} prediction files expected, {n_expected - len(missing) - len(wrong)} OK, "
          f"{len(missing)} missing, {len(wrong)} from another split or incomplete")
    for title, names in (("Missing", missing), ("Outdated or incomplete", wrong)):
        for name in names:
            print(f"  {title} {name}")
    return not missing and not wrong


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=["prepare", "finish", "check"])
    parser.add_argument("--results", nargs="+", default=[],
                        help="for finish, the zip files or folders from Kaggle and Colab")
    parser.add_argument("--skip-b0", action="store_true", help="for prepare, do not train B0")
    args = parser.parse_args()
    cfg = load_config("configs/data.yaml")
    outputs = resolve(cfg["paths"]["outputs"])
    if args.action == "prepare":
        prepare(cfg, outputs, not args.skip_b0)
        return
    if args.action == "finish":
        import_results(args.results, outputs)
    complete = check(cfg, outputs)
    if args.action == "finish":
        if not complete:
            raise SystemExit("The evaluation was not run, because some results are missing or outdated (list above).")
        step("05_evaluate.py")


if __name__ == "__main__":
    main()
