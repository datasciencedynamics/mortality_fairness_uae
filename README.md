<p align="left">
  <img src="https://raw.githubusercontent.com/datasciencedynamics/datasciencedynamics.github.io/refs/heads/main/Astro/public/data_science_dynamics_logo.svg" alt="Data Science Dynamics" width="250"/>
</p>
<table border="0" cellspacing="0" cellpadding="0">
  <tr>
    <td valign="middle">
      <h1>UAE Mortality Fairness Audit</h1>
      <p>A fairness auditing pipeline for mortality prediction models trained on a United Arab Emirates patient cohort. The project evaluates subgroup performance across demographic strata using bootstrapped disparity metrics, calibration curves, and threshold sensitivity analysis, with the <code>equiboots</code> library providing the fairness assessment layer.</p>
    </td>
    <td valign="middle" width="200" align="center">
      <img src="https://raw.githubusercontent.com/datasciencedynamics/kidney_uae/refs/heads/main/assets/uae-kidney-logo.svg" alt="UAE Mortality Fairness Audit" width="200"/>
    </td>
  </tr>
</table>

# Kidney Function and Mortality in the United Arab Emirates

Machine learning pipeline for all-cause mortality prediction and sex-stratified
fairness auditing in a public UAE cardiovascular risk cohort (Al-Shamsi et al.,
n = 1,186).

The project trains four classifiers (logistic regression, random forest,
XGBoost, CatBoost), evaluates them under a common protocol, and runs a fairness
audit comparing model behavior across sex. The audit includes a decomposition of
the false positive rate disparity (Chouldechova identity) and an ablation that
removes sex from the feature set entirely.

---

## Setup

After cloning, run once:

    pip install -r requirements.txt
    git config core.hooksPath .githooks

The hook strips notebook outputs automatically on commit (via `nbstripout`).
CI rejects notebooks with outputs, so skipping this means your PR will fail.

## Data

| Item | Value |
|---|---|
| Source | Al-Shamsi et al., public deposit (Mendeley Data, doi:10.17632/ppfwfpprbc.1) |
| License | CC BY-NC 4.0 |
| Records | 1,186 patients, 112 deaths |
| Raw file | `data/raw/kidney_uae.xlsx` |
| Outcome | All-cause mortality (`outcome`) |

Data is not redistributed in this repository. Download it from the original
deposit and place it in `data/raw/` before running the pipeline.

---

## Requirements

- Python 3.12
- See `requirements.txt`

```bash
make create_venv
source kidney_venv/bin/activate
make requirements
```

Or with conda:

```bash
conda create -n conda_kidney python=3.12
conda activate conda_kidney
make requirements
```

---

## Quick start

```bash
make create_folders          # scaffold data/, models/, notebooks/
make preproc_train_eval      # full pipeline: preprocess -> train -> evaluate -> ablation
make mlflow_ui               # inspect runs at http://localhost:5501
```

---

## Project layout

```
kidney_uae/
├── core/                        # shared utilities
│   ├── config.py                # model and pipeline configuration
│   ├── constants.py
│   ├── functions.py             # plotting, threshold sweep, FPR decomposition,
│   │                            #   calibration by group
│   └── model_registry.py        # loads champion models by selection metric
├── data/                        # not tracked
│   ├── raw/                     # source Excel
│   ├── interim/
│   ├── processed/               # parquet artifacts + logs
│   │   └── inference/
│   └── external/
├── modeling/
│   ├── train.py                 # model training + hyperparameter search
│   ├── evaluation.py            # held-out evaluation, calibration, metrics
│   ├── performance_bootstrap.py # bootstrap CIs for test-set performance
│   ├── threshold_audit.py       # fairness audit at common thresholds
│   └── did_stability.py         # repeated-split stability of the ablation effect
├── preprocessing/
│   ├── data_gen.py              # raw Excel -> df.parquet
│   ├── preprocessing.py         # cleaning, zero-handling
│   └── feat_gen.py              # feature construction -> X.parquet, y.parquet
├── notebooks/
│   ├── Kidney_UAE_EDA.ipynb                        # exploratory data analysis
│   ├── Additional_EDA.ipynb                        # correlation matrix, supplementary EDA
│   ├── table_1.ipynb                               # cohort characteristics table
│   ├── performance_assessment.ipynb                # model performance, calibration by sex
│   ├── shap_analysis.ipynb                         # SHAP feature attributions
│   ├── cph_sensitivity_analysis.ipynb              # Cox PH sensitivity analysis
│   ├── bias_fairness.ipynb                         # fairness audit, primary model
│   ├── bias_fairness_sex_ablated.ipynb             # fairness audit, sex removed
│   ├── bias_fairness_ablation_comparison.ipynb     # primary vs ablated, FPR decomposition
│   └── threshold_sensitivity.ipynb                 # disparities across thresholds
├── models/
│   ├── results/<outcome>/       # training logs per model + pipeline
│   └── eval/<outcome>/          # evaluation logs and analysis CSVs
├── .githooks/                   # pre-commit hook (nbstripout)
└── Makefile
```

---

## The Makefile

The Makefile is the orchestration layer. Every stage is a target, targets
compose into pipelines, and all stdout is teed to a log file so runs are
reproducible after the fact.

### Configuration variables

Set at the top of the file:

| Variable | Purpose |
|---|---|
| `PROJECT_NAME` | Project identifier |
| `PYTHON_VERSION` | Interpreter version (3.12) |
| `VENV_DIR` | Virtualenv directory (`kidney_venv`) |
| `CONDA_ENV_NAME` | Conda environment name |
| `RAW_DATA` | Path to source Excel |
| `PROCESSED_DATA` | Path to `df.parquet` |
| `OUTCOMES` | Outcome variables to loop over |
| `PIPELINES` | Pipeline variants (default `orig`; `orig_no_sex` is used by `cat_no_sex`) |
| `SCORING` | Tuning metric (`average_precision`) |
| `PRETRAINED` | `0` = train from scratch, `1` = calibrate an existing model |

`RAW_DATA` and `PROCESSED_DATA` use `?=`, so they can be overridden at the
command line without editing the file:

```bash
make data_gen RAW_DATA=/path/to/other.xlsx
```

### Environment and setup

| Target | Does |
|---|---|
| `init_config` | Interactive rename of project + variables (cross-platform sed) |
| `check_vars` | Prints the variables that still need real values |
| `create_venv` | Builds the virtualenv |
| `activate_venv` | Prints the activation command |
| `clean_venv` | Removes the virtualenv |
| `requirements` | Upgrades pip, installs `requirements.txt` |
| `create_folders` | Scaffolds the full directory tree, per-outcome subdirs |
| `clean` | Deletes `.pyc` files and `__pycache__` |
| `clean_dir` | Removes `data/` entirely |
| `mlflow_ui` | MLflow UI on port 5501, backend `mlruns` |

### Preprocessing

| Target | Input | Output |
|---|---|---|
| `data_gen` | Raw Excel | `data/processed/df.parquet` |
| `data_prep_preprocessing_training` | `df.parquet` | `df_sans_zero.parquet` |
| `feat_gen_training` | `df_sans_zero.parquet` | `X.parquet`, `y.parquet` |
| `preproc_pipeline` | | All three, in order |
| `clean_data` | | Removes the processed parquet + csv |

`data_gen` is the one true file-based rule in the Makefile:

```make
$(PROCESSED_DATA): $(RAW_DATA) $(DATA_GEN_SCRIPT)
```

It only re-runs when the raw data or the generation script is newer than the
output. Everything downstream is phony and re-runs on every invocation.

### Training

One target per algorithm, each looping over `OUTCOMES` × `PIPELINES`:

| Target | Model |
|---|---|
| `train_logistic_regression` | `--model-type lr` |
| `train_random_forest` | `--model-type rf` |
| `train_xgboost` | `--model-type xgb` |
| `train_catboost` | `--model-type cat` |
| `train_all_models` | All four |

Logs land in `models/results/<outcome>/<model>_<pipeline>.txt`. When
`PRETRAINED=1`, the suffix `_prefit` is appended so calibration runs don't
overwrite training runs:

```bash
make train_catboost PRETRAINED=1
```

### Evaluation

| Target | Model |
|---|---|
| `eval_logistic_regression` | lr |
| `eval_random_forest` | rf |
| `eval_xgboost` | xgb |
| `eval_catboost` | cat |
| `eval_all_models` | All four |

Logs land in `models/eval/<outcome>/<model>_eval_<pipeline>.txt`.

### Fairness ablation

```make
cat_no_sex:
	$(MAKE) train_catboost PIPELINES=orig_no_sex
	$(MAKE) eval_catboost PIPELINES=orig_no_sex
```

This is the sex-ablated arm of the fairness analysis: CatBoost retrained with
sex removed from the feature set, then evaluated under the same protocol. The
recursive `$(MAKE)` call overrides `PIPELINES` for the sub-invocation only, so
the parent configuration is untouched.

Paired with `notebooks/bias_fairness_sex_ablated.ipynb` and
`notebooks/bias_fairness_ablation_comparison.ipynb`, this supports the finding
that dropping the sensitive attribute did not reduce the false positive rate
disparity and widened the sex gap in discrimination.

### Supplementary analyses

These targets run the slower bootstrap and refitting analyses as scripts (for
example in `tmux`), write CSVs and logs to `models/eval/<outcome>/`, and the
notebooks read those CSVs back in. Run them before the notebooks that use them.

| Target | Script | Output | Used in |
|---|---|---|---|
| `performance_bootstrap` | `performance_bootstrap.py` | `performance_bootstrap.csv` | `performance_assessment.ipynb` (Table 2 CIs) |
| `threshold_audit` | `threshold_audit.py` | `threshold_audit.csv` | `threshold_sensitivity.ipynb` (Table S2) |
| `did_stability` | `did_stability.py` | `did_stability.csv` | Repeated-split stability of the AUROC change |

| Variable | Default | Purpose |
|---|---|---|
| `PERF_BOOTS` | `5000` | Resamples for the performance bootstrap |
| `THR_LIST` | `0.06 0.08 0.09 0.10 0.15` | Common thresholds for the fairness audit |
| `THR_BOOTS` | `5001` | Resamples per threshold |
| `DID_SPLITS` | `20` | Repeated stratified splits (the manuscript uses 100) |
| `DID_METRIC` | `valid Average Precision` | Champion selection metric |

```bash
make performance_bootstrap
make threshold_audit
make did_stability DID_SPLITS=100
```

### Explainability

| Target | Does |
|---|---|
| `model_explainer` | Selects the best model by K-Fold Average Precision |
| `model_explanations_training` | SHAP values on training data, top 5 features |
| `model_explaining_training` | Both, in order |
| `model_explanations_inference` | SHAP values on inference data |

### Inference

| Target | Does |
|---|---|
| `data_prep_preprocessing_inference` | Preprocessing in inference mode |
| `feat_gen_inference` | Feature generation in inference mode |
| `predict` | Best-model predictions to CSV |
| `preproc_pipeline_inf` | All three, in order |

### Composite pipelines

| Target | Chain |
|---|---|
| `preproc_pipeline` | data_gen → preprocessing → feat_gen |
| `train_eval_pipeline` | train_all → eval_all → cat_no_sex |
| `preproc_train_eval` | preproc → train_all → eval_all → cat_no_sex |
| `preproc_pipeline_inf` | inference preprocessing → feat_gen → predict |

### Help

`.DEFAULT_GOAL := help`, so a bare `make` prints available rules. The help text
is generated by a Python regex over the Makefile itself, picking up any target
preceded by a `##` comment line.

---

## Reproducing the analysis

```bash
make create_folders
make preproc_pipeline
make train_eval_pipeline
make performance_bootstrap
make threshold_audit
make did_stability DID_SPLITS=100
```

Then run the notebooks:

1. `Kidney_UAE_EDA.ipynb`, `Additional_EDA.ipynb`, `table_1.ipynb`: cohort description, correlation matrix, Table 1
2. `performance_assessment.ipynb`: discrimination, calibration, bootstrap CIs, calibration by sex
3. `shap_analysis.ipynb`: SHAP attributions
4. `bias_fairness.ipynb`: sex-stratified audit of the primary model
5. `bias_fairness_sex_ablated.ipynb`: audit of the model with sex removed
6. `bias_fairness_ablation_comparison.ipynb`: primary vs ablated comparison, FPR decomposition, paired test of the AUROC change
7. `threshold_sensitivity.ipynb`: disparities across thresholds
8. `cph_sensitivity_analysis.ipynb`: Cox proportional hazards sensitivity analysis

---

## Citation

If you use this code, please cite the source dataset:

> Al-Shamsi S, Govender RD, King J. [dataset]. Mendeley Data. doi:10.17632/ppfwfpprbc.1. CC BY-NC 4.0.

---

## License

Code released under MIT. Source data is CC BY-NC 4.0 and belongs to its original
authors.