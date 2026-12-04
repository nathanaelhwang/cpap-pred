# CPAP adherence prediction

Analysis code for the three development and internal-validation phases of our CPAP adherence study. External validation is excluded.

## Repository guide

| Folder | Purpose | Main entry points |
| --- | --- | --- |
| [`phase1_baseline_associations/`](phase1_baseline_associations/) | Baseline factors associated with adherence | `impute_predictors.py`, `run_adjusted_associations.py` |
| [`phase2_adherence_prediction/`](phase2_adherence_prediction/) | Predict adherence from baseline, early CPAP data, or both | `train_baseline.py`, `train_early_cpap.py`, `train_daily_cpap.py` |
| [`phase3_trajectory_analysis/`](phase3_trajectory_analysis/) | Identify weekly use trajectories and predict class membership | `build_weekly_trajectories.py`, `fit_latent_trajectories.R`, `train_trajectory_classifier.py` |

Phase 1 uses incremental logistic regression adjusted for age, sex, race/ethnicity, and study year. The primary outcome is Month-12 mean CPAP use ≥4 hours/night; secondary outcomes are ≥2 hours/night, any use, and CMS 90-day adherence.

Phase 2 also includes parsimonious and questionnaire/sleep-study feature sets (`train_parsimonious_*.py`, `train_questionnaire_sleep.py`), a logistic comparator, first-use sensitivity and CMS subgroup analyses, decision curves, and temporal calibration. The shared XGBoost implementation is `xgboost_pipeline.py`.

Phase 3 includes the same reduced-feature classifiers, pairwise evaluation and SHAP attribution, and temporal calibration. Its published trajectory identification uses **R/lcmm**; the Python scripts build features and train/evaluate the classifiers. Early predictors cover first-use days 1–7, and trajectory targets cover days 8–364.

## Setup

Use Python 3.12 in a conda environment:

```sh
conda create -n cpap-pred python=3.12
conda activate cpap-pred
conda install -c conda-forge --file requirements.txt
```

Trajectory fitting additionally requires R with `lcmm`, `arrow`, `data.table`, and `ggplot2`. The binary XGBoost pipeline defaults to CUDA; set `DEVICE = "cpu"` in `xgboost_pipeline.py` for CPU execution. The trajectory classifier also accepts `--device cpu`.

## Inputs and running

**Patient data are not distributed.** These scripts start from the study's prepared, row-aligned cohorts; they do not reconstruct the cohorts from source EHR extracts. Input column definitions are documented in the paper's supplementary material, with feature selections and transformations in the scripts.

Run all commands from the repository root using `python -m` so imports between phases resolve. Local input locations are defined near the top of the scripts:

- `data/final_v4/ins_74k`, `ins_15k`, and `ins_15k_noquest`: prepared baseline predictors and outcomes. For example, `ins_15k/X_15k_ins.parquet` and `y_15k_ins_1yr_4h.parquet`; temporal files add `_temp` before the extension.
- `data/final_v4/cpap-pred-full-20260717.csv`: the prepared cohort used to reconstruct splits and study year.
- `data/source/daily_cpap.csv` and `data/source/setup_dates.csv`: local inputs to the early-use and weekly-trajectory builders.
- `data/final_v4_imputed`, `data/final_v4_earlycpap`, `data/final_v4_daybyday`, and `data/final_v4_traj`: locally generated intermediate datasets.

Change these path constants to your authorized local locations as needed. No input files are downloaded. Scripts generate local datasets, predictions, models, tables, and figures; these outputs are ignored by Git. Some intermediate files contain patient linkage fields and must remain in the authorized local environment.

Typical workflow:

```sh
# Phase 1: imputation, then the published association analysis
python -m phase1_baseline_associations.impute_predictors
python -m phase1_baseline_associations.run_adjusted_associations --eval both

# Phase 2: baseline and cumulative early-use prediction
python -m phase2_adherence_prediction.train_baseline
python -m phase2_adherence_prediction.build_early_cpap_features
python -m phase2_adherence_prediction.build_daily_cpap_features
python -m phase2_adherence_prediction.train_early_cpap
python -m phase2_adherence_prediction.train_daily_cpap

# Phase 3: omit first-use week 1 from the trajectory targets
python -m phase3_trajectory_analysis.build_weekly_trajectories --start-week 1
```

For trajectory identification, screen 1–8 cubic Gaussian classes in 5,000 training patients, then refit the selected four-class model using the same controls:

```sh
Rscript phase3_trajectory_analysis/fit_latent_trajectories.R --cohort 15k --start-week 1 --holdout-frac 0.2 --subsample 5000 --kmax 8 --degree 3 --analysis-dir results/trajectory/post-7-cpap-usage
Rscript phase3_trajectory_analysis/fit_latent_trajectories.R --cohort 15k --start-week 1 --holdout-frac 0.2 --subsample 5000 --kmax 8 --degree 3 --final-k 4 --analysis-dir results/trajectory/post-7-cpap-usage
python -m phase3_trajectory_analysis.train_trajectory_classifier --assign results/trajectory/post-7-cpap-usage/gbtm_assign_mean_hrs_night_ho20_w01_15k_k4.csv --feature-set baseline --tag gbtm_k4_post7_baseline_only --analysis-dir results/trajectory/post-7-cpap-usage/baseline-only --shap-importance
```

Repeat classifier training with `--feature-set use7_only` and `use7_full`, distinct `--tag` values, and separate output directories. The classifier preserves the trajectory model's training/test/temporal assignments. Training scripts with an argument parser document their options via `--help`; `--smoke` runs shortened training and still requires local data.

## Analysis notes

- Training uses nested 5×5 cross-validation, 40 Optuna trials per outer fold, seed 42, and 2,000 bootstrap resamples unless a smoke run is requested.
- Early CPAP windows overlap the CMS outcome window; the early-use pipelines flag this overlap. Month-12 outcomes use a separate later window.
- Phase 1 imputation is fitted in the earlier-date cohort before its internal split, as in the original analysis. Temporal data do not inform that fit.
- `first_use_month12_sensitivity.py` re-anchors both the early-use predictors and Month-12 outcomes to first positive use. The `setup*` and `use*` configurations in the other Phase 2 runners compare predictor anchors against the stored outcomes.
- Historical artifact labels such as `upenn_parsimonious`, `somnoware`, `15k`, and `d330_360` are retained for compatibility with the original analyses. The reduced-feature scripts here train on the KPSC development cohort.
- Filenames and imports were simplified and local paths adapted for this repository. Full reproduction requires the original study data and compatible software; data are not included.
