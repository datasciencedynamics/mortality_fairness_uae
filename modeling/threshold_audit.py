#!/usr/bin/env python
"""Bootstrap fairness audit at a set of common thresholds.

The audit in the manuscript evaluates each model at its own F1-optimal
threshold (0.080 with sex, 0.090 with sex removed). This script repeats the
same equiboots audit, with identical resampling, stratification, seeds, and
Bonferroni adjustment, at a list of thresholds applied to both models. It
answers two questions: whether the reported disparities depend on the chosen
operating point, and how the two models compare at the same operating point.

Each threshold and model pair is a full 5,001-resample audit, so the run takes
several minutes. Results are written in long format (one row per model,
threshold, and metric) for loading in `notebooks/threshold_sensitivity.ipynb`.

Run from the project root, or via `make threshold_audit`.

Usage
-----
    python modeling/threshold_audit.py \
        --features-path ./data/processed/X.parquet \
        --labels-path ./data/processed/y.parquet \
        --outcome outcome \
        --thresholds 0.06 --thresholds 0.08 --thresholds 0.09 \
        --thresholds 0.10 --thresholds 0.15 \
        --out models/eval/outcome/threshold_audit.csv
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd
import typer
from tqdm.auto import tqdm

app = typer.Typer(add_completion=False, help=__doc__)

# Same 16 metrics as the primary audit, so the Bonferroni adjustment matches
# Tables 3 and 4 of the manuscript
TEST_CONFIG = {
    "test_type": "bootstrap_test",
    "alpha": 0.05,
    "adjust_method": "bonferroni",
    "confidence_level": 0.95,
    "tail_type": "two_tailed",
    "metrics": [
        "Accuracy_diff",
        "Precision_diff",
        "Recall_diff",
        "F1_Score_diff",
        "Specificity_diff",
        "TP_Rate_diff",
        "FP_Rate_diff",
        "FN_Rate_diff",
        "TN_Rate_diff",
        "Prevalence_diff",
        "Predicted_Prevalence_diff",
        "ROC_AUC_diff",
        "Average_Precision_Score_diff",
        "Log_Loss_diff",
        "Brier_Score_diff",
        "Calibration_AUC_diff",
    ],
}

# Threshold-dependent metrics written to the output, with display names
REPORT = {
    "FP_Rate_diff": "FPR",
    "Predicted_Prevalence_diff": "Predicted prevalence",
    "TP_Rate_diff": "TPR",
    "Precision_diff": "PPV",
    "Specificity_diff": "Specificity",
}


################################################################################
# core
################################################################################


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


def run_audit(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    thr: float,
    fairness_df: pd.DataFrame,
    num_bootstraps: int,
    reference_group: str,
):
    """Bootstrap fairness audit at one threshold. Returns significance results.

    Mirrors `run_audit` in bias_fairness_ablation_comparison.ipynb, with the
    threshold passed in rather than read from the model.
    """
    import equiboots as eqb

    y_pred = (y_prob >= thr).astype(int)

    # Seeds built exactly as in the audit notebooks
    int_list = np.linspace(0, len(y_true), num=len(y_true), dtype=int).tolist()

    eq = eqb.EquiBoots(
        y_true=y_true,
        y_pred=y_pred,
        y_prob=y_prob,
        fairness_df=fairness_df,
        fairness_vars=["sex"],
        seeds=int_list,
        reference_groups=[reference_group],
        task="binary_classification",
        bootstrap_flag=True,
        num_bootstraps=num_bootstraps,
        boot_sample_size=len(y_true),
        group_min_size=1,
        balanced=False,
        stratify_by_outcome=True,
    )
    eq.set_fix_seeds(int_list)
    eq.grouper(groupings_vars=["sex"])

    boot_data = eq.slicer("sex")
    boot_metrics = eq.get_metrics(boot_data)
    diffs = eq.calculate_differences(boot_metrics, "sex")
    return eq.analyze_statistical_significance(
        metric_dict=boot_metrics,
        var_name="sex",
        test_config=TEST_CONFIG,
        differences=diffs,
    )


def threshold_audit(
    y_true: np.ndarray,
    probs: dict,
    fairness_df: pd.DataFrame,
    thresholds: List[float],
    num_bootstraps: int = 5001,
    reference_group: str = "Male",
    comparison_group: str = "Female",
    progress: bool = True,
) -> pd.DataFrame:
    """Run the audit for every model and threshold. Returns long-format rows."""
    runs = [(name, thr) for name in probs for thr in thresholds]
    rows = []

    stream, is_tty = progress_stream()
    bar = tqdm(
        runs,
        desc="audits",
        unit="audit",
        file=stream,
        disable=not progress or not (is_tty or stream.isatty()),
        leave=False,
        dynamic_ncols=True,
    )

    for name, thr in bar:
        bar.set_postfix(model=name, thr=f"{thr:.3f}")
        sig = run_audit(
            y_true, probs[name], thr, fairness_df, num_bootstraps, reference_group
        )
        for key, label in REPORT.items():
            res = sig[comparison_group][key]
            lo, hi = res.confidence_interval or (np.nan, np.nan)
            rows.append(
                {
                    "model": name,
                    "threshold": thr,
                    "metric": label,
                    "diff": res.statistic,
                    "lo": lo,
                    "hi": hi,
                    "p_value": res.p_value,
                    "sig": bool(res.is_significant),
                }
            )

    bar.close()
    if is_tty:
        stream.close()
    return pd.DataFrame(rows)


################################################################################
# reporting
################################################################################


def display_table(df: pd.DataFrame, models: List[str]) -> pd.DataFrame:
    """Format as "diff (lo to hi)*", one column per model."""
    df = df.copy()
    df["cell"] = df.apply(
        lambda r: f"{r['diff']:+.3f} ({r['lo']:+.3f} to {r['hi']:+.3f})"
        + ("*" if r["sig"] else ""),
        axis=1,
    )
    return df.pivot_table(
        index=["threshold", "metric"],
        columns="model",
        values="cell",
        aggfunc="first",
    )[models]


################################################################################
# cli
################################################################################


@app.command()
def run(
    features_path: Path = typer.Option(
        Path("./data/processed/X.parquet"), "--features-path", help="feature matrix"
    ),
    labels_path: Path = typer.Option(
        Path("./data/processed/y.parquet"), "--labels-path", help="labels"
    ),
    outcome: str = typer.Option("outcome", "--outcome", help="outcome column"),
    sex_col: str = typer.Option("sex", "--sex-col", help="protected attribute column"),
    primary_key: str = typer.Option(
        "cat_outcome", "--primary-key", help="registry key, model with sex"
    ),
    ablated_key: str = typer.Option(
        "cat_outcome_no_sex", "--ablated-key", help="registry key, model without sex"
    ),
    metric_name: str = typer.Option(
        "valid Average Precision", "--metric-name", help="champion selection metric"
    ),
    thresholds: List[float] = typer.Option(
        [0.06, 0.08, 0.09, 0.10, 0.15],
        "--thresholds",
        help="thresholds to audit; repeat the flag for each value",
    ),
    num_bootstraps: int = typer.Option(5001, "--num-bootstraps", min=100),
    progress: bool = typer.Option(
        True, "--progress/--no-progress", help="show the per-audit bar"
    ),
    out: Optional[Path] = typer.Option(
        None, "--out", help="write long-format results CSV here"
    ),
) -> None:
    """Repeat the bootstrap fairness audit at common thresholds for both models."""
    from core.model_registry import load_best_per_algo

    X = pd.read_parquet(features_path)
    y = pd.read_parquet(labels_path)[outcome].squeeze()

    if sex_col not in X.columns:
        raise typer.BadParameter(f"{sex_col!r} not in X: {list(X.columns)}")

    champs = load_best_per_algo(metric=metric_name)
    for key in (primary_key, ablated_key):
        if key not in champs:
            raise typer.BadParameter(f"{key!r} not in registry: {list(champs)}")

    models = {"With sex": champs[primary_key], "Sex removed": champs[ablated_key]}

    # Held-out test set; both models share the same partition
    X_test, y_test = models["With sex"].get_test_data(X, y)
    y_test = np.asarray(y_test).ravel().astype(int)

    # Sex labels for equiboots, coded 1 = male, 0 = female
    fairness_df = (
        X_test[sex_col]
        .map({1: "Male", 0: "Female"})
        .astype(str)
        .to_frame()
        .reset_index()
    )

    # Calibrated probabilities; the ablated pipeline drops sex internally
    probs = {name: m.predict_proba(X_test)[:, 1] for name, m in models.items()}

    is_woman = (X_test[sex_col] == 0).to_numpy()
    typer.echo(
        f"test set {len(y_test)} rows, {int(y_test.sum())} events | "
        f"women {int(is_woman.sum())}, {int(y_test[is_woman].sum())} events"
    )
    for name, m in models.items():
        typer.echo(
            f"  selected threshold ({name}): {m.threshold['average_precision']:.3f}"
        )
    typer.echo(
        f"auditing thresholds {', '.join(f'{t:.3f}' for t in thresholds)} | "
        f"{num_bootstraps} bootstraps each"
    )

    df = threshold_audit(
        y_test,
        probs,
        fairness_df,
        thresholds=list(thresholds),
        num_bootstraps=num_bootstraps,
        progress=progress,
    )

    with pd.option_context("display.width", 200):
        typer.echo("\n" + display_table(df, list(models)).to_string())

    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out, index=False)
        typer.echo(f"\nwrote {out}")


def main() -> None:
    app()


if __name__ == "__main__":
    main()
