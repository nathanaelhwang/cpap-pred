"""Build KNN-imputed model-ready datasets for the final_v4 cohort.

Consumes the three pre-built subsets in ``data/final_v4`` via the
*identical* encode step used by the tree pipeline (``run_overnight.load_and_encode``)
so the logistic-regression features line up 1:1 with the XGBoost features.

Missing-data policy (per user decision, 2026-07-19):
  * ``med_adherence`` (~48% missing = no pharmacy PDC record) and
    ``insomnia_days_supply`` (~92% missing = no insomnia-med record) are
    *informatively missing*. For each: add a ``<col>_missing`` 0/1 indicator,
    then fill the value with 0. These columns are excluded from the KNN distance
    metric (their artificial zeros must not define neighbours).
  * Every other column with missingness (vitals, positional AHI/ODI, area-SES,
    med counts) is **KNN-imputed** (k=5): standardize (NaN-aware) -> KNN in
    z-space -> inverse-transform back to raw units. Observed cells are preserved
    exactly; only previously-NaN cells change.

Leakage posture: the scaler + imputer are FIT on the standard cohort and applied
to the temporal cohort (temporal never informs the fit, so the external temporal
holdout stays clean). The imputer is fit on the full standard cohort before the
downstream 80/20 split, so a negligible feature-only (never outcome) information
bleed reaches the internal test split; the temporal AUC is the rigorous number.

Output mirrors the source layout under ``data/final_v4_imputed``:
  ins_{74k,15k,15k_noquest}/X_{tag}_ins.parquet          (imputed, standard)
                            X_{tag}_ins_temp.parquet      (imputed, temporal)
                            y_{tag}_ins_{outcome}.parquet (copied unchanged)
                            y_{tag}_ins_{outcome}_temp.parquet
Plus a per-set ``_impute_manifest.csv`` (per-column method + #cells filled).

Run under conda env ``myenv2`` (pyarrow 21, sklearn 1.7):
    python -m phase1_baseline_associations.impute_predictors
"""
from __future__ import annotations

import logging
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import KNNImputer
from sklearn.preprocessing import StandardScaler

import phase2_adherence_prediction.xgboost_pipeline as ro  # noqa: E402  (reuse the exact load+encode)

# ---------------------------------------------------------------------------
SRC_ROOT = Path(__file__).resolve().parents[1] / Path("data/final_v4")
OUT_ROOT = Path(__file__).resolve().parents[1] / Path("data/final_v4_imputed")
FAMILIES = {"74k": "ins_74k", "15k": "ins_15k", "15k_noquest": "ins_15k_noquest"}
OUTCOMES = ["cms", "1yr_any", "1yr_2h", "1yr_4h"]

# Informatively-missing -> indicator + zero-fill (NOT KNN).
ZERO_FILL_COLS = ("med_adherence", "insomnia_days_supply")
KNN_K = 5

log = logging.getLogger("impute_v4")


def _apply_zero_fill(X: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Split off the informatively-missing columns: build 0/1 indicators, zero-fill
    the values, and return (knn_frame_without_them, special_frame_with_indicators,
    special_names). Pure per-row, so it is identical across standard/temporal."""
    present = [c for c in ZERO_FILL_COLS if c in X.columns]
    ind = {f"{c}_missing": X[c].isna().astype("int64") for c in present}
    special = pd.concat([X[present].fillna(0.0), pd.DataFrame(ind, index=X.index)], axis=1)
    knn_frame = X.drop(columns=present)
    return knn_frame, special, present


def build_family(tag: str, folder_name: str) -> None:
    t0 = time.time()
    src = SRC_ROOT / folder_name
    out = OUT_ROOT / folder_name
    out.mkdir(parents=True, exist_ok=True)

    # ---- load + encode exactly like the tree pipeline (drops Unnamed:0 &
    #      cpap_setup_date, inf/neg-ODI -> NaN, categoricals -> numeric) ----
    ro.DATA_ROOT = SRC_ROOT
    ro.FAMILIES = FAMILIES
    X, X_temp, _ = ro.load_and_encode(tag)
    log.info("[%s] encoded standard=%s temporal=%s", tag, X.shape, X_temp.shape)

    # ---- informatively-missing columns: indicator + zero-fill ----
    Xk, Xspecial, special_names = _apply_zero_fill(X)
    Xtk, Xtspecial, _ = _apply_zero_fill(X_temp)
    log.info("[%s] zero-fill+indicator cols: %s", tag, special_names)

    knn_cols = list(Xk.columns)
    miss_before = Xk.isna().sum()

    # ---- NaN-aware standardize (fit on standard) ----
    scaler = StandardScaler().fit(Xk.to_numpy(dtype="float64"))
    Zk = scaler.transform(Xk.to_numpy(dtype="float64"))
    Ztk = scaler.transform(Xtk.to_numpy(dtype="float64"))

    # ---- KNN impute in z-space (fit on standard donors), back to raw units ----
    #      Keep OBSERVED cells exactly (only NaN cells take the KNN value) so the
    #      scale/inverse round-trip can't leave float noise on complete 0/1 flags
    #      (that noise otherwise breaks binary-vs-continuous detection downstream).
    imputer = KNNImputer(n_neighbors=KNN_K, weights="distance")
    imputer.fit(Zk)
    Zk_imp = pd.DataFrame(scaler.inverse_transform(imputer.transform(Zk)),
                          columns=knn_cols, index=Xk.index)
    Ztk_imp = pd.DataFrame(scaler.inverse_transform(imputer.transform(Ztk)),
                           columns=knn_cols, index=Xtk.index)
    Xk_imp = Xk.where(Xk.notna(), Zk_imp)
    Xtk_imp = Xtk.where(Xtk.notna(), Ztk_imp)

    # ---- reassemble: knn block + special(zero-filled) + indicators ----
    X_out = pd.concat([Xk_imp, Xspecial], axis=1)
    Xt_out = pd.concat([Xtk_imp, Xtspecial], axis=1)
    assert not X_out.isna().any().any(), "NaN remains in standard after imputation"
    assert not Xt_out.isna().any().any(), "NaN remains in temporal after imputation"
    assert list(X_out.columns) == list(Xt_out.columns), "std/temporal columns misaligned"

    # ---- write X (imputed) ----
    X_out.to_parquet(out / f"X_{tag}_ins.parquet")
    Xt_out.to_parquet(out / f"X_{tag}_ins_temp.parquet")

    # ---- copy y files unchanged ----
    for o in OUTCOMES:
        for suf in ("", "_temp"):
            fn = f"y_{tag}_ins_{o}{suf}.parquet"
            shutil.copyfile(src / fn, out / fn)

    # ---- manifest (per-column method + cells filled, aggregate only) ----
    rows = []
    for c in knn_cols:
        n = int(miss_before[c])
        rows.append({"column": c, "method": "knn_k5" if n else "complete",
                     "cells_imputed_standard": n,
                     "pct_missing_standard": round(n / len(Xk), 4)})
    for c in special_names:
        n = int(X[c].isna().sum())
        rows.append({"column": c, "method": "zero_fill+indicator",
                     "cells_imputed_standard": n,
                     "pct_missing_standard": round(n / len(X), 4)})
    pd.DataFrame(rows).to_csv(out / "_impute_manifest.csv", index=False)

    n_imp_cols = int((miss_before > 0).sum())
    log.info("[%s] KNN-imputed %d cols; wrote %d features (%d rows std / %d temp) in %.1fs",
             tag, n_imp_cols, X_out.shape[1], len(X_out), len(Xt_out), time.time() - t0)


def main() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.StreamHandler()],
    )
    logging.getLogger("overnight").setLevel(logging.WARNING)  # quiet the reused module
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    log.info("Building final_v4_imputed -> %s", OUT_ROOT)
    # small (fast) cohorts first so any bug surfaces before the ~10-min 74k KNN
    for tag in ("15k_noquest", "15k", "74k"):
        build_family(tag, FAMILIES[tag])
    log.info("ALL DONE -> %s", OUT_ROOT)


if __name__ == "__main__":
    main()
