"""Overnight CPAP-adherence model training pipeline.

Source: the pre-built subsets in `final_v2/ins_{95k,18k,18k_noquest}` (user-supplied).

Trains 12 XGBoost models = 3 cohort families x {cms, 1yr_any, 1yr_2h, 1yr_4h}:

  * 95k          - all patients,                no questionnaire features
  * 18k          - questionnaire-complete set,  incl. questionnaire features
  * 18k_noquest  - the SAME patients as 18k,    questionnaire removed
                   (ablation: isolates the questionnaire contribution on a fixed cohort;
                    its feature set is identical to 95k's)

DROP_COLS (`Unnamed: 0`, `cpap_setup_date`) are removed from the features -- export
artifacts / date metadata, not predictors. Everything else is used as supplied.
SMOKING_STATUS (Never/Former/Current/Unknown) is one-hot encoded like RACE_ETH.

Per model: encode categoricals -> stratified 80/20 split (seed 42) -> nested CV
(5 outer x 5 inner, Optuna 40 trials) -> median of per-fold params refit on the full
training set -> joblib -> test + temporal eval with bootstrap 95% CIs -> SHAP on the
held-out test set (tabular importance + direction, top-20 beeswarm).

Deliverables land in models/, results/predicted_proba/, results/performance/,
results/shap/, images/shap/. Per-model artifacts are written after every model and
the performance summary is written idempotently (re-running a model REPLACES its
rows, never duplicates), so a crash + restart is safe. Use --resume to skip models
whose .joblib already exists and pick up where a crashed run left off.

Run under conda env `myenv2` (pyarrow 21, xgboost 3.x, optuna, shap).

    python -m phase2_adherence_prediction.xgboost_pipeline                 # full run, all 12 models
    python -m phase2_adherence_prediction.xgboost_pipeline --resume        # resume: skip already-trained models
    python -m phase2_adherence_prediction.xgboost_pipeline --smoke         # fast end-to-end sanity run (SMOKE_* artifacts)
    python -m phase2_adherence_prediction.xgboost_pipeline --models model_18k_cms model_95k_cms
"""
from __future__ import annotations

import argparse
import gc
import json
import logging
import time
import traceback
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: no display in a detached process
import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
import shap
import xgboost as xgb
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split

import joblib

optuna.logging.set_verbosity(optuna.logging.WARNING)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
DATA_ROOT = Path(__file__).resolve().parents[1] / Path("data/final_v2")
PROJ_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = PROJ_ROOT / "models"
PROBA_DIR = PROJ_ROOT / "results" / "tree-based" / "predicted_proba"
PERF_DIR = PROJ_ROOT / "results" / "tree-based" / "performance"
SHAP_DIR = PROJ_ROOT / "results" / "tree-based" / "shap"
IMG_DIR = PROJ_ROOT / "images" / "shap"
LOG_DIR = PROJ_ROOT / "logs"

# ---------------------------------------------------------------------------
# Cohort families -> pre-built subset folders (user-supplied, already split)
#   folder/X_{tag}_ins.parquet, X_{tag}_ins_temp.parquet,
#          y_{tag}_ins_{outcome}.parquet, y_{tag}_ins_{outcome}_temp.parquet
# ---------------------------------------------------------------------------
FAMILIES: dict[str, str] = {
    "95k": "ins_95k",
    "18k": "ins_18k",
    "18k_noquest": "ins_18k_noquest",
}

# Subset file-name templates, so a wrapper whose folders use a different naming
# convention can point at them without forking this module.
X_TEMPLATE = "X_{tag}_ins{suffix}.parquet"
Y_TEMPLATE = "y_{tag}_ins_{okey}{suffix}.parquet"
SMOKE_MODEL = "model_18k_cms"  # default single model exercised by --smoke

# Non-feature columns dropped if present:
#   Unnamed: 0       - stray CSV-export row id (unique per row; AUC ~0.50; memorisable)
#   cpap_setup_date  - raw date string; treatment-initiation / outcome-window anchor and
#                      metadata, not a clinical predictor -> drop (like MRN / dates)
DROP_COLS: tuple[str, ...] = ("Unnamed: 0", "cpap_setup_date")

OUTCOMES: list[tuple[str, str]] = [
    ("cms", "adherence_flag"),
    ("1yr_any", "out_anyuse_d330_360"),
    ("1yr_2h", "out_ge2h_d330_360_mean"),
    ("1yr_4h", "out_ge4h_d330_360_mean"),
]

# ---------------------------------------------------------------------------
# Model registry: (name, family, outcome_key, y_column) -- 3 families x 4 outcomes
# ---------------------------------------------------------------------------
MODELS: list[tuple[str, str, str, str]] = [
    (f"model_{fam}_{okey}", fam, okey, ycol)
    for fam in FAMILIES
    for okey, ycol in OUTCOMES
]

# ---------------------------------------------------------------------------
# Config (matches the provided training template)
# ---------------------------------------------------------------------------
N_OUTER, N_INNER = 5, 5
N_TRIALS = 40
N_ESTIMATORS_CEIL = 10000
EARLY_STOP = 50
SEED = 42
TEST_SIZE = 0.2
N_BOOT = 2000  # bootstrap resamples for AUC 95% CI
DEVICE = "cuda"  # set to "cpu" to force CPU
SUMMARY_NAME = "performance_summary.csv"  # main() switches this to a smoke variant
ART_PREFIX = ""  # main() sets "SMOKE_" under --smoke so smoke never touches real artifacts


def art(name: str) -> str:
    """Artifact basename (prefixed in smoke mode to isolate from real deliverables)."""
    return f"{ART_PREFIX}{name}"

# ---------------------------------------------------------------------------
# Categorical encoding (matches the older finished-sets pipeline)
# ---------------------------------------------------------------------------
GENDER_MAP = {"F": 0.0, "M": 1.0}  # U/O -> NaN
INCOME_MAP = {"<= $45,000": 0.0, "$45,001-$80,000": 1.0, "$80,001+": 2.0}  # None -> NaN
STUDY_MAP = {"HSAT": 0.0, "PSG": 1.0}
# nominal categoricals -> one-hot (whichever are present); SMOKING_STATUS keeps
# its explicit "Unknown" level as its own column (informative missingness).
ONEHOT_COLS = ("RACE_ETH", "BEDTIME", "WAKETIME", "SMOKING_STATUS")

# Desaturation-index columns where a negative value is a div-by-zero artifact
# (impossible for an ODI); documented cleaning (DATA_OVERVIEW scratchpad/40_patch_odi.py).
INVALID_NEGATIVE_COLS = ("ODI4PCT_NONSUPINE",)


def clean_numeric(X: pd.DataFrame, tag: str, which: str) -> pd.DataFrame:
    """Data-quality fix applied identically to every split (pure per-row):
      1. +/-inf -> NaN  (XGBoost rejects inf; these are div-by-zero artifacts)
      2. negative desaturation-index values -> NaN  (physiologically impossible)
    XGBoost then treats the NaNs as missing. Logged for transparency."""
    X = X.copy()
    num = X.select_dtypes("number")
    n_inf = int(np.isinf(num.to_numpy(dtype="float64")).sum())
    if n_inf:
        X = X.replace([np.inf, -np.inf], np.nan)
    n_neg = 0
    for c in INVALID_NEGATIVE_COLS:
        if c in X.columns:
            neg = X[c] < 0
            k = int(neg.sum())
            if k:
                X.loc[neg, c] = np.nan
                n_neg += k
    log.info("  clean X_%s%s: inf->NaN=%d invalid-neg->NaN=%d", tag, which, n_inf, n_neg)
    return X

log = logging.getLogger("overnight")


# ===========================================================================
# Encoding
# ===========================================================================
def build_onehot_categories(
    X_full: pd.DataFrame, X_temp: pd.DataFrame
) -> dict[str, list]:
    """Fixed category schema per one-hot column = union of categories seen in the
    standard and temporal cohorts, so encoded columns line up across splits.
    Uses no outcome information -> not leakage."""
    cats: dict[str, list] = {}
    for c in ONEHOT_COLS:
        if c in X_full.columns:
            union = set(X_full[c].dropna().unique()) | set(X_temp[c].dropna().unique())
            cats[c] = sorted(map(str, union))
    return cats


def encode_features(X: pd.DataFrame, onehot_cats: dict[str, list]) -> pd.DataFrame:
    """Deterministic per-row encoding of the string columns to an all-numeric frame.
    Column order follows the original column order (dummies expanded in place)."""
    pieces: list[pd.DataFrame] = []
    for c in X.columns:
        if c == "GENDER":
            pieces.append(X[[c]].apply(lambda s: s.map(GENDER_MAP)).astype("float64"))
        elif c == "h_med_income_gp":
            pieces.append(
                X[[c]].apply(lambda s: s.map(INCOME_MAP)).astype("float64")
            )
        elif c == "HSAT/PSG":
            enc = X[c].map(STUDY_MAP).astype("float64").rename("HSAT_PSG")
            pieces.append(enc.to_frame())
        elif c in onehot_cats:
            cat = pd.Categorical(X[c].astype("object"), categories=onehot_cats[c])
            dummies = pd.get_dummies(cat, prefix=c).astype("float64")
            dummies.index = X.index
            pieces.append(dummies)
        else:
            pieces.append(X[[c]])
    out = pd.concat(pieces, axis=1)
    # Fail fast if any non-numeric column slipped through.
    nonnum = [c for c in out.columns if not pd.api.types.is_numeric_dtype(out[c])]
    if nonnum:
        raise ValueError(f"Non-numeric columns remain after encoding: {nonnum}")
    return out


# ===========================================================================
# Nested CV (verbatim structure from the provided template; seeded sampler,
# logging instead of prints, no tty progress bar)
# ===========================================================================
def nested_cv(
    X_train: np.ndarray, y_train: np.ndarray
) -> tuple[np.ndarray, list[float], list[dict]]:
    X = X_train
    y = y_train

    outer_cv = StratifiedKFold(n_splits=N_OUTER, shuffle=True, random_state=SEED)
    oof_pred = np.zeros(len(y))
    outer_scores: list[float] = []
    best_params_per_fold: list[dict] = []

    for fold_idx, (train_idx, test_idx) in enumerate(outer_cv.split(X, y)):
        X_tr, X_te = X[train_idx], X[test_idx]
        y_tr, y_te = y[train_idx], y[test_idx]

        inner_cv = StratifiedKFold(n_splits=N_INNER, shuffle=True, random_state=SEED)

        def objective(trial: optuna.Trial) -> float:
            params = {
                "learning_rate": trial.suggest_float("learning_rate", 1e-3, 0.3, log=True),
                "max_depth": trial.suggest_int("max_depth", 3, 10),
                "subsample": trial.suggest_float("subsample", 0.5, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
                "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
                "n_estimators": N_ESTIMATORS_CEIL,
                "eval_metric": "auc",
                "early_stopping_rounds": EARLY_STOP,
                "tree_method": "hist",
                "device": DEVICE,
                "random_state": SEED,
            }
            aucs, best_iters = [], []
            for step, (in_tr, in_val) in enumerate(inner_cv.split(X_tr, y_tr), start=1):
                model = xgb.XGBClassifier(**params)
                model.fit(
                    X_tr[in_tr], y_tr[in_tr],
                    eval_set=[(X_tr[in_val], y_tr[in_val])], verbose=False,
                )
                p = model.predict_proba(X_tr[in_val])[:, 1]
                aucs.append(roc_auc_score(y_tr[in_val], p))
                best_iters.append(model.best_iteration + 1)
                del model
                trial.report(float(np.mean(aucs)), step)
                if trial.should_prune():
                    raise optuna.TrialPruned()
            trial.set_user_attr("mean_best_iter", int(np.mean(best_iters)))
            return float(np.mean(aucs))

        study = optuna.create_study(
            direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=SEED),
            pruner=optuna.pruners.MedianPruner(n_startup_trials=10, n_warmup_steps=1),
        )
        study.optimize(objective, n_trials=N_TRIALS, show_progress_bar=False)

        best_params = study.best_params
        best_n_est = study.best_trial.user_attrs["mean_best_iter"]

        final_model = xgb.XGBClassifier(
            **best_params, n_estimators=best_n_est, eval_metric="auc",
            tree_method="hist", device=DEVICE, random_state=SEED,
        )
        final_model.fit(X_tr, y_tr, verbose=False)
        oof_pred[test_idx] = final_model.predict_proba(X_te)[:, 1]
        fold_auc = roc_auc_score(y_te, oof_pred[test_idx])
        outer_scores.append(fold_auc)
        best_params_per_fold.append({**best_params, "n_estimators": best_n_est})
        del final_model
        gc.collect()

        n_pruned = sum(t.state == optuna.trial.TrialState.PRUNED for t in study.trials)
        log.info(
            "    [outer fold %d/%d] fold AUC=%.4f n_est=%d pruned=%d/%d "
            "running mean AUC=%.4f +/- %.4f",
            fold_idx + 1, N_OUTER, fold_auc, best_n_est, n_pruned, len(study.trials),
            float(np.mean(outer_scores)), float(np.std(outer_scores)),
        )

    return oof_pred, outer_scores, best_params_per_fold


def median_params(
    fold_list: list[dict],
    int_params: tuple[str, ...] = ("max_depth", "min_child_weight", "n_estimators"),
) -> dict:
    med: dict = {}
    for key in fold_list[0]:
        vals = [fold[key] for fold in fold_list]
        m = np.median(vals)
        med[key] = int(round(m)) if key in int_params else round(float(m), 6)
    return med


# ===========================================================================
# Metrics
# ===========================================================================
def bootstrap_auc_ci(
    y_true: np.ndarray, y_score: np.ndarray,
    n_boot: int | None = None, seed: int = SEED, alpha: float = 0.05,
) -> tuple[float, float, float]:
    """Point AUC + stratified-bootstrap percentile 95% CI (resample within each
    class to preserve prevalence and guarantee both classes in every resample)."""
    n_boot = N_BOOT if n_boot is None else n_boot  # read live global, not frozen default
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score, dtype=float)
    auc = float(roc_auc_score(y_true, y_score))
    rng = np.random.default_rng(seed)
    pos = np.where(y_true == 1)[0]
    neg = np.where(y_true == 0)[0]
    boots = np.empty(n_boot)
    for b in range(n_boot):
        idx = np.concatenate([
            rng.choice(pos, size=len(pos), replace=True),
            rng.choice(neg, size=len(neg), replace=True),
        ])
        boots[b] = roc_auc_score(y_true[idx], y_score[idx])
    lo, hi = np.percentile(boots, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return auc, float(lo), float(hi)


# ===========================================================================
# SHAP
# ===========================================================================
def _to_2d_shap(sv) -> np.ndarray:
    """Normalize shap_values output to a 2D (n, n_features) array for the positive
    class across shap/xgboost version variants."""
    if isinstance(sv, list):  # [class0, class1]
        sv = sv[-1]
    sv = np.asarray(sv)
    if sv.ndim == 3:  # (n, features, classes)
        sv = sv[..., -1]
    return sv


def shap_report(
    model: xgb.XGBClassifier, X_test_enc: pd.DataFrame, name: str
) -> pd.DataFrame:
    """Tabular SHAP importance (mean |shap|) + direction on the held-out test set,
    and a top-20 beeswarm PNG. Direction = sign of corr(feature value, shap value),
    falling back to the sign of the mean signed shap when corr is undefined.
    The model is already on CPU (set after the final fit) so SHAP runs off-GPU."""
    explainer = shap.TreeExplainer(model)
    sv = _to_2d_shap(explainer.shap_values(X_test_enc))

    xs = X_test_enc.to_numpy(dtype="float64")
    mean_abs = np.abs(sv).mean(axis=0)
    mean_signed = sv.mean(axis=0)

    corr = np.full(sv.shape[1], np.nan)
    for j in range(sv.shape[1]):
        xj, sj = xs[:, j], sv[:, j]
        mask = ~np.isnan(xj)
        if mask.sum() >= 2 and np.std(xj[mask]) > 0 and np.std(sj[mask]) > 0:
            corr[j] = np.corrcoef(xj[mask], sj[mask])[0, 1]

    def label(i: int) -> str:
        c = corr[i]
        s = c if not np.isnan(c) else mean_signed[i]
        if s > 0:
            return "positive"
        if s < 0:
            return "negative"
        return "n/a"

    tbl = (
        pd.DataFrame({
            "feature": list(X_test_enc.columns),
            "mean_abs_shap": mean_abs,
            "mean_shap": mean_signed,
            "dir_corr": corr,
            "direction": [label(i) for i in range(sv.shape[1])],
        })
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )
    tbl.insert(0, "rank", np.arange(1, len(tbl) + 1))
    tbl.to_csv(SHAP_DIR / f"{art(name)}_shap_importance.csv", index=False)

    plt.figure()
    shap.summary_plot(sv, X_test_enc, max_display=20, show=False, plot_size=(10, 8))
    plt.title(f"{name} — SHAP (top 20, held-out test)")
    plt.tight_layout()
    plt.savefig(IMG_DIR / f"{art(name)}_shap_beeswarm.png", dpi=150, bbox_inches="tight")
    plt.close("all")
    return tbl


# ===========================================================================
# Per-model driver
# ===========================================================================
def write_perf_rows(rows: list[dict]) -> None:
    """Idempotent write to the cumulative performance summary: replace any existing
    rows for this (model, eval_set) rather than blindly appending, so re-running a
    model never duplicates its rows. Survives crashes (rewritten after every model)."""
    path = PERF_DIR / SUMMARY_NAME
    new = pd.DataFrame(rows)
    if path.exists():
        old = pd.read_csv(path)
        keys = set(zip(new["model"], new["eval_set"]))
        mask = [(m, e) not in keys for m, e in zip(old["model"], old["eval_set"])]
        out = pd.concat([old[mask], new], ignore_index=True)
    else:
        out = new
    out.to_csv(path, index=False)


def run_one_model(
    name: str, tag: str, outcome_key: str, ycol: str,
    X_enc: pd.DataFrame, X_temp_enc: pd.DataFrame, folder: Path,
) -> dict:
    t0 = time.time()
    log.info("=" * 70)
    log.info("MODEL %s  (cohort=%s outcome=%s -> %s)", name, tag, outcome_key, ycol)

    # ---- outcome + external temporal labels ----
    y_full = pd.read_parquet(
        folder / Y_TEMPLATE.format(tag=tag, okey=outcome_key, suffix="")).iloc[:, 0]
    y_full = pd.Series(np.asarray(y_full).astype(int), index=X_enc.index)
    y_temp = pd.read_parquet(
        folder / Y_TEMPLATE.format(tag=tag, okey=outcome_key, suffix="_temp")).iloc[:, 0]
    y_temp = np.asarray(y_temp).astype(int)

    # ---- stratified 80/20 split (per-outcome; seed 42) ----
    X_train, X_test, y_train, y_test = train_test_split(
        X_enc, y_full, test_size=TEST_SIZE, stratify=y_full, random_state=SEED,
    )
    log.info(
        "    n_train=%d n_test=%d n_temporal=%d n_features=%d | "
        "train prev=%.4f test prev=%.4f temp prev=%.4f",
        len(X_train), len(X_test), len(X_temp_enc), X_enc.shape[1],
        y_train.mean(), y_test.mean(), y_temp.mean(),
    )

    # ---- nested CV on the training portion ----
    Xtr_arr = X_train.astype("float32").to_numpy()
    ytr_arr = y_train.to_numpy().astype(int)
    oof_pred, outer_scores, best_params_per_fold = nested_cv(Xtr_arr, ytr_arr)
    oof_auc, oof_lo, oof_hi = bootstrap_auc_ci(ytr_arr, oof_pred)
    log.info(
        "    pooled OOF AUC=%.4f [%.4f, %.4f] | mean per-fold=%.4f +/- %.4f",
        oof_auc, oof_lo, oof_hi, float(np.mean(outer_scores)), float(np.std(outer_scores)),
    )

    # ---- median params -> refit on the FULL training set ----
    params = median_params(best_params_per_fold)
    log.info("    median params: %s", params)
    final_model = xgb.XGBClassifier(
        **params, eval_metric="auc", tree_method="hist",
        device=DEVICE, random_state=SEED,
    )
    final_model.fit(Xtr_arr, ytr_arr, verbose=False)
    final_model.set_params(device="cpu")  # portable joblib + CPU inference (no device warning)

    # ---- save model (CPU-portable) ----
    joblib.dump(final_model, MODELS_DIR / f"{art(name)}.joblib")

    # ---- evaluate: held-out test + external temporal ----
    Xte_arr = X_test.astype("float32").to_numpy()
    Xtemp_arr = X_temp_enc.astype("float32").to_numpy()
    test_pred = final_model.predict_proba(Xte_arr)[:, 1]
    temp_pred = final_model.predict_proba(Xtemp_arr)[:, 1]
    test_auc, test_lo, test_hi = bootstrap_auc_ci(y_test.to_numpy(), test_pred)
    temp_auc, temp_lo, temp_hi = bootstrap_auc_ci(y_temp, temp_pred)
    log.info("    TEST AUC=%.4f [%.4f, %.4f]", test_auc, test_lo, test_hi)
    log.info("    TEMPORAL AUC=%.4f [%.4f, %.4f]", temp_auc, temp_lo, temp_hi)

    # ---- save predicted probabilities (row_id = positional index in source file) ----
    pd.DataFrame(
        {"row_id": X_train.index, "y_true": ytr_arr, "y_pred_proba": oof_pred}
    ).to_csv(PROBA_DIR / f"{art(name)}_oof_proba.csv", index=False)
    pd.DataFrame(
        {"row_id": X_test.index, "y_true": y_test.to_numpy(), "y_pred_proba": test_pred}
    ).to_csv(PROBA_DIR / f"{art(name)}_test_proba.csv", index=False)
    pd.DataFrame(
        {"row_id": X_temp_enc.index, "y_true": y_temp, "y_pred_proba": temp_pred}
    ).to_csv(PROBA_DIR / f"{art(name)}_temporal_proba.csv", index=False)

    # ---- persist per-model params/metadata + performance rows BEFORE SHAP, so a
    #      plotting hiccup can never drop a fully-trained model from the summary ----
    meta = {
        "model": name, "cohort": tag, "outcome_key": outcome_key, "y_column": ycol,
        "n_train": int(len(X_train)), "n_test": int(len(X_test)),
        "n_temporal": int(len(X_temp_enc)), "n_features": int(X_enc.shape[1]),
        "features": list(X_enc.columns),
        "outer_fold_aucs": [float(s) for s in outer_scores],
        "best_params_per_fold": best_params_per_fold,
        "median_params": params,
        "oof_auc": oof_auc, "test_auc": test_auc, "temporal_auc": temp_auc,
        "config": {
            "n_outer": N_OUTER, "n_inner": N_INNER, "n_trials": N_TRIALS,
            "n_estimators_ceil": N_ESTIMATORS_CEIL, "early_stop": EARLY_STOP,
            "seed": SEED, "test_size": TEST_SIZE, "n_boot": N_BOOT, "device": DEVICE,
        },
    }
    (PERF_DIR / f"{art(name)}_params.json").write_text(json.dumps(meta, indent=2, default=str))

    common = {"model": name, "cohort": tag, "outcome": outcome_key,
              "ci_method": "bootstrap_percentile", "n_boot": N_BOOT}
    write_perf_rows([
        {**common, "eval_set": "oof_cv", "n": len(ytr_arr), "n_pos": int(ytr_arr.sum()),
         "prevalence": round(float(ytr_arr.mean()), 4),
         "auc": round(oof_auc, 4), "ci_low": round(oof_lo, 4), "ci_high": round(oof_hi, 4)},
        {**common, "eval_set": "test", "n": len(y_test), "n_pos": int(y_test.sum()),
         "prevalence": round(float(y_test.mean()), 4),
         "auc": round(test_auc, 4), "ci_low": round(test_lo, 4), "ci_high": round(test_hi, 4)},
        {**common, "eval_set": "temporal", "n": len(y_temp), "n_pos": int(y_temp.sum()),
         "prevalence": round(float(y_temp.mean()), 4),
         "auc": round(temp_auc, 4), "ci_low": round(temp_lo, 4), "ci_high": round(temp_hi, 4)},
    ])

    # ---- SHAP on the held-out test set (isolated: a plotting failure degrades only
    #      the SHAP deliverable, never the already-persisted model/metrics) ----
    shap_ok = True
    try:
        shap_report(final_model, X_test, name)
    except Exception as e:  # noqa: BLE001
        shap_ok = False
        log.error("    SHAP failed for %s (model + metrics already saved): %s\n%s",
                  name, e, traceback.format_exc())

    del final_model
    gc.collect()
    elapsed = time.time() - t0
    log.info("    DONE %s in %.1f min (shap_ok=%s)", name, elapsed / 60, shap_ok)
    return {
        "status": "ok", "elapsed_sec": round(elapsed, 1), "shap_ok": shap_ok,
        "oof_auc": oof_auc, "test_auc": test_auc, "temporal_auc": temp_auc,
    }


# ===========================================================================
# Orchestration
# ===========================================================================
def load_and_encode(family: str) -> tuple[pd.DataFrame, pd.DataFrame, Path]:
    """Load a pre-built subset (already split into standard/temporal by the user),
    drop the stray export index, clean, and encode. Encoding is a pure per-row
    transform, so applying it before the train/test split introduces no leakage;
    the one-hot schema is shared across the standard and temporal frames."""
    folder = DATA_ROOT / FAMILIES[family]
    X = pd.read_parquet(
        folder / X_TEMPLATE.format(tag=family, suffix="")).reset_index(drop=True)
    X_temp = pd.read_parquet(
        folder / X_TEMPLATE.format(tag=family, suffix="_temp")).reset_index(drop=True)

    dropped = [c for c in DROP_COLS if c in X.columns]
    X = X.drop(columns=dropped)
    X_temp = X_temp.drop(columns=[c for c in DROP_COLS if c in X_temp.columns])
    log.info("cohort %s: dropped artifact cols %s", family, dropped)

    X = clean_numeric(X, family, "")
    X_temp = clean_numeric(X_temp, family, "_temp")
    cats = build_onehot_categories(X, X_temp)
    X_enc = encode_features(X, cats)
    X_temp_enc = encode_features(X_temp, cats)
    assert list(X_enc.columns) == list(X_temp_enc.columns), "encoded columns misaligned"
    log.info("cohort %s: X=%s X_temp=%s -> %d encoded features",
             family, X.shape, X_temp.shape, X_enc.shape[1])
    return X_enc, X_temp_enc, folder


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true",
                    help="fast sanity run (few trials/folds, 1 model unless --models)")
    ap.add_argument("--models", nargs="*", default=None,
                    help="subset of model names to run")
    ap.add_argument("--resume", action="store_true",
                    help="skip models whose .joblib already exists (safe crash-resume)")
    args = ap.parse_args()

    global N_TRIALS, N_OUTER, N_INNER, N_BOOT, SUMMARY_NAME, ART_PREFIX
    if args.smoke:
        N_TRIALS, N_OUTER, N_INNER, N_BOOT = 4, 2, 2, 200
        SUMMARY_NAME = "performance_summary_smoke.csv"
        ART_PREFIX = "SMOKE_"  # isolate every smoke artifact from real deliverables

    for d in (MODELS_DIR, PROBA_DIR, PERF_DIR, SHAP_DIR, IMG_DIR, LOG_DIR):
        d.mkdir(parents=True, exist_ok=True)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    tag_suffix = "_smoke" if args.smoke else ""
    logfile = LOG_DIR / f"overnight_train_{ts}{tag_suffix}.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.FileHandler(logfile, encoding="utf-8"),
                  logging.StreamHandler()],
    )

    selected = MODELS
    if args.models:
        unknown = sorted(set(args.models) - {m[0] for m in MODELS})
        if unknown:
            raise SystemExit(f"unknown model name(s): {unknown}\navailable: "
                             f"{[m[0] for m in MODELS]}")
        selected = [m for m in MODELS if m[0] in set(args.models)]
    elif args.smoke:
        # smallest cohort + the questionnaire feature set -> fastest end-to-end exercise
        selected = [m for m in MODELS if m[0] == SMOKE_MODEL]

    log.info("Overnight run start: %d model(s); smoke=%s; device=%s; log=%s",
             len(selected), args.smoke, DEVICE, logfile)
    log.info("Models: %s", [m[0] for m in selected])

    progress_path = PERF_DIR / ("progress_smoke.json" if args.smoke else "progress.json")
    progress: dict = {"started": ts, "smoke": args.smoke, "device": DEVICE, "models": {}}

    def save_progress() -> None:
        progress_path.write_text(json.dumps(progress, indent=2, default=str))

    save_progress()

    # each cohort family is loaded + encoded once, then reused across its 4 outcomes
    encoded_cache: dict[str, tuple[pd.DataFrame, pd.DataFrame, Path]] = {}
    run_start = time.time()
    for name, tag, outcome_key, ycol in selected:
        if args.resume and (MODELS_DIR / f"{art(name)}.joblib").exists():
            log.info("SKIP %s (--resume: joblib already exists)", name)
            progress["models"][name] = {"status": "skipped_resume"}
            save_progress()
            continue
        progress["models"][name] = {"status": "running"}
        save_progress()
        try:
            if tag not in encoded_cache:
                encoded_cache[tag] = load_and_encode(tag)
            X_enc, X_temp_enc, folder = encoded_cache[tag]
            result = run_one_model(
                name, tag, outcome_key, ycol, X_enc, X_temp_enc, folder,
            )
            progress["models"][name] = result
        except Exception as e:  # noqa: BLE001 - keep going to the next model
            log.error("MODEL %s FAILED: %s\n%s", name, e, traceback.format_exc())
            progress["models"][name] = {"status": "error", "error": str(e)}
        save_progress()

    total = time.time() - run_start
    n_ok = sum(1 for v in progress["models"].values() if v.get("status") == "ok")
    progress["finished"] = datetime.now().strftime("%Y%m%d_%H%M%S")
    progress["total_min"] = round(total / 60, 1)
    save_progress()
    log.info("=" * 70)
    log.info("ALL DONE: %d/%d models succeeded in %.1f min", n_ok, len(selected), total / 60)
    log.info("Performance summary: %s", PERF_DIR / SUMMARY_NAME)


if __name__ == "__main__":
    main()
