#!/usr/bin/env python
"""Bootstrap confidence intervals for test-set performance of every champion.

Reproduces the bootstrap behind Table 2 of the manuscript: each champion model
is evaluated on the held-out test set at its own validation-selected threshold,
with percentile intervals from stratified resampling via model_tuner's
`evaluate_bootstrap_metrics`. Results are written in long format (one row per
model and metric) for loading in `notebooks/performance_assessment.ipynb`.

Run from the project root, or via `make performance_bootstrap`.

Usage
-----
    python modeling/performance_bootstrap.py \
        --features-path ./data/processed/X.parquet \
        --labels-path ./data/processed/y.parquet \
        --outcome outcome \
        --out models/eval/outcome/performance_bootstrap.csv
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import typer
from tqdm.auto import tqdm

app = typer.Typer(add_completion=False, help=__doc__)

# Display title -> model registry key, in the column order of Table 2
MODELS = {
    "CatBoost": "cat_outcome",
    "CatBoost (sex removed)": "cat_outcome_no_sex",
    "XGBoost": "xgb_outcome",
    "Random Forest": "rf_outcome",
    "Logistic Regression": "lr_outcome",
}

BOOT_METRICS = [
    "roc_auc",
    "average_precision",
    "precision",
    "recall",
    "specificity",
    "f1",
    "neg_brier_score",
]


# --------------------------------------------------------------------------
# core
# --------------------------------------------------------------------------
def progress_stream():
    """Stream for the progress bar, and whether it needs closing.

    The Makefile runs this as `... 2>&1 | tee`, so stderr is a pipe. Writing
    to /dev/tty reaches the terminal directly and keeps the log clean. Falls
    back to stderr where there is no controlling terminal.
    """
    try:
        return open("/dev/tty", "w"), True
    except OSError:
        return sys.stderr, False


def performance_bootstrap(
    models: dict,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    num_resamples: int = 5000,
    seed: int = 222,
    progress: bool = True,
) -> pd.DataFrame:
    """Bootstrap every model at its own threshold. Returns long-format rows."""
    from model_tuner import evaluate_bootstrap_metrics

    y_bs = pd.Series(np.asarray(y_test).ravel()).reset_index(drop=True)
    results = []

    stream, is_tty = progress_stream()
    bar = tqdm(
        list(models.items()),
        desc="models",
        unit="model",
        file=stream,
        disable=not progress or not (is_tty or stream.isatty()),
        leave=False,
        dynamic_ncols=True,
    )

    for title, model in bar:
        bar.set_postfix(model=title)
        thr = next(iter(model.threshold.values()))
        y_prob = pd.Series(model.predict_proba(X_test)[:, 1]).reset_index(drop=True)

        df = evaluate_bootstrap_metrics(
            y=y_bs,
            y_pred_prob=y_prob,
            metrics=BOOT_METRICS,
            threshold=thr,
            n_samples=len(y_bs),
            num_resamples=num_resamples,
            stratify=y_bs,
            model_type="classification",
            ci_method="percentile",
            random_state=seed,
        )
        df.insert(0, "Model", title)
        df.insert(1, "Threshold", thr)
        results.append(df)

    bar.close()
    if is_tty:
        stream.close()
    return pd.concat(results, ignore_index=True)


# --------------------------------------------------------------------------
# cli
# --------------------------------------------------------------------------
@app.command()
def run(
    features_path: Path = typer.Option(
        Path("./data/processed/X.parquet"), "--features-path", help="feature matrix"
    ),
    labels_path: Path = typer.Option(
        Path("./data/processed/y.parquet"), "--labels-path", help="labels"
    ),
    outcome: str = typer.Option("outcome", "--outcome", help="outcome column"),
    metric_name: str = typer.Option(
        "valid Average Precision", "--metric-name", help="champion selection metric"
    ),
    num_resamples: int = typer.Option(5000, "--num-resamples", min=100),
    seed: int = typer.Option(222, "--seed"),
    progress: bool = typer.Option(
        True, "--progress/--no-progress", help="show the per-model bar"
    ),
    out: Optional[Path] = typer.Option(
        None, "--out", help="write long-format results CSV here"
    ),
) -> None:
    """Bootstrap test-set performance for every champion model."""
    from core.model_registry import load_best_per_algo

    X = pd.read_parquet(features_path)
    y = pd.read_parquet(labels_path)[outcome].squeeze()

    champs = load_best_per_algo(metric=metric_name)
    missing = [k for k in MODELS.values() if k not in champs]
    if missing:
        raise typer.BadParameter(f"{missing} not in registry: {list(champs)}")
    models = {title: champs[key] for title, key in MODELS.items()}

    # Held-out test set; all champions share the same partition
    X_test, y_test = models["Logistic Regression"].get_test_data(X, y)
    y_test = np.asarray(y_test).ravel().astype(int)

    typer.echo(
        f"test set {len(y_test)} rows, {int(y_test.sum())} events | "
        f"{num_resamples} resamples, seed={seed}"
    )

    df = performance_bootstrap(
        models,
        X_test,
        y_test,
        num_resamples=num_resamples,
        seed=seed,
        progress=progress,
    )

    with pd.option_context("display.width", 200, "display.max_rows", 200):
        typer.echo("\n" + df.round(3).to_string(index=False))

    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out, index=False)
        typer.echo(f"\nwrote {out}")


def main() -> None:
    app()


if __name__ == "__main__":
    main()
