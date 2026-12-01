from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys

from prefect import flow, task

ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from eda_report import run_eda  # noqa: E402


@task(name="Run Bilingual EDA")
def eda_task(
    train_path: str = "data/iitb_train_cleaned.csv",
    val_path: str = "data/iitb_validation_raw.csv",
    out_dir: str = "reports",
) -> dict:
    return run_eda(
        train_path=Path(train_path),
        val_path=Path(val_path),
        out_dir=Path(out_dir),
    )


@task(name="Train Bilingual Alignment & Log MLflow")
def train_task(
    train_path: str = "data/iitb_train_cleaned.csv",
    val_path: str = "data/iitb_validation_raw.csv",
    max_rows: int = 2000,
    eval_limit: int = 100,
    abstention_threshold: float = 0.55,
    n_components: int = 64,
    max_features: int = 15000,
    ridge_alpha: float = 1.0,
    experiment_name: str = "KWB_Bilingual_Alignment",
) -> int:
    cmd = [
        sys.executable,
        str(SRC_DIR / "train_bilingual.py"),
        "--train-path",
        train_path,
        "--val-path",
        val_path,
        "--max-rows",
        str(max_rows),
        "--eval-limit",
        str(eval_limit),
        "--abstention-threshold",
        str(abstention_threshold),
        "--n-components",
        str(n_components),
        "--max-features",
        str(max_features),
        "--ridge-alpha",
        str(ridge_alpha),
        "--experiment-name",
        experiment_name,
    ]
    completed = subprocess.run(cmd, cwd=str(ROOT_DIR), check=True)
    return completed.returncode


@flow(name="KWB Bilingual MLOps Pipeline")
def kwb_mlops_flow(
    max_rows: int = 2000,
    eval_limit: int = 100,
    abstention_threshold: float = 0.55,
) -> dict:
    eda_summary = eda_task()
    train_rc = train_task(
        max_rows=max_rows,
        eval_limit=eval_limit,
        abstention_threshold=abstention_threshold,
    )
    return {
        "train_return_code": train_rc,
        "train_rows": eda_summary["train"]["row_count"],
        "val_rows": eda_summary["validation"]["row_count"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run KWB Prefect orchestration flow.")
    parser.add_argument("--max-rows", type=int, default=2000)
    parser.add_argument("--eval-limit", type=int, default=100)
    parser.add_argument("--abstention-threshold", type=float, default=0.55)
    args = parser.parse_args()

    result = kwb_mlops_flow(
        max_rows=args.max_rows,
        eval_limit=args.eval_limit,
        abstention_threshold=args.abstention_threshold,
    )
    print("Prefect flow finished:", result)


if __name__ == "__main__":
    main()
