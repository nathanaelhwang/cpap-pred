"""Build the early-CPAP-use feature sets for the final_v4 15k cohort.

Question: how much of long-term PAP adherence is predictable from the first
week / fortnight / month of device telemetry alone, and how much do the
baseline EHR + sleep-study + questionnaire features add on top?

Eight feature configurations, each written in the layout `xgboost_pipeline.py`
already consumes (X_{tag}.parquet / y_{tag}_{outcome}.parquet + _temp twins):

    setup7  setup14  setup30   - window = N calendar nights from setup_dt
    use7    use14    use30     - window = N calendar nights from the first night
                                 the patient actually used the device (usage>0)
    setup7_full  use7_full     - the same 7-day window PLUS the full 15k
                                 baseline feature set (EHR + sleep study +
                                 questionnaire), to size the incremental value

Per window, 8 telemetry features. Exposure metrics divide by N (a night not
used really is zero hours); therapy-quality metrics divide by the number of
USED nights, because a night the mask was never on has no leak / pressure /
residual-AHI measurement to average (these fields are null exactly when
usage=0). Patients with no used night in the window get NaN for the quality
metrics, which XGBoost routes natively on the unimputed data.

    mean_hrs_night     mean hours/night over all N nights          (/N)
    pct_nights_used    nights with usage>0, percent                (/N)
    pct_nights_ge4h    nights with usage>=240 min, percent         (/N)
    mean_usage_used    mean minutes/night on used nights           (/used)
    mean_leak95_lpm    mean 95th-pct leak, L/min, on used nights   (/used)
    mean_p95_cmh2o     mean 95th-pct pressure, cmH2O, used nights  (/used)
    mean_rahi          mean residual AHI, events/h, on used nights (/used)
    p95_available      1 if any used night reported a pressure     (0/1)

Two source-data corrections are applied once in `load_nights`, so every window
inherits them (see that function for the verification behind each).

`p95_available` is a deliberate diagnostic: pressure reporting is an artefact
of device era (1% of used nights in 2020 vs 86% in 2023) and is absent for
29.5% of patients outright, so "p95 is missing" is usable by the model as a
proxy for calendar time. Keeping the flag explicit means SHAP will show that
directly instead of hiding it inside the NaN branch.

Rows are the final_v4 ins_15k cohort in its exact stored order, so the y
parquets and the baseline X are reused verbatim from `final_v4/ins_15k` and
alignment with existing v4 artifacts is guaranteed by construction.

Run under conda env `myenv2` (pyarrow 21, duckdb).

    python -m phase2_adherence_prediction.build_early_cpap_features
    python -m phase2_adherence_prediction.build_early_cpap_features --rescan   # re-read the 42GB daily CSV
"""
from __future__ import annotations

import argparse
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
DAILY_SRC = str(Path(__file__).resolve().parents[1] / "data/source/daily_cpap.csv")
SETUP_DATES = str(Path(__file__).resolve().parents[1] / "data/source/setup_dates.csv")
V4 = Path(__file__).resolve().parents[1] / Path("data/final_v4")
FULL17 = V4 / "cpap-pred-full-20260717.csv"
OUT_ROOT = Path(__file__).resolve().parents[1] / Path("data/final_v4_earlycpap")
NIGHTS_CACHE = OUT_ROOT / "_early_nights_15k.parquet"

# Questionnaire completeness gate defining the 15k cohort (verbatim from
# create_subsets_ins.ipynb / v4_subsets.py -- reproduced, not re-derived).
QUEST_COLS = [
    'CONTACT_DATE', 'ESS1', 'ESS2', 'ESS3', 'ESS4', 'ESS5', 'ESS6', 'ESS7', 'ESS8', 'GASP',
    'SLEEPY', 'DROWSYDRIVING', 'CLAUST', 'MEDS', 'PARTNER', 'PARASOMNIA', 'SLEEPATTACK',
    'SLEEPHALLUCINATION', 'CATAPLEXY', 'ISI1', 'ISI2', 'ISI3', 'ISI4', 'ISI5', 'ISI6', 'ISI7',
    'PHQ1', 'PHQ2', 'FOSQ1', 'FOSQ2', 'FOSQ3', 'FOSQ4', 'FOSQ5', 'FOSQ6', 'FOSQ7', 'FOSQ8',
    'FOSQ9', 'FOSQ10', 'PTSD', 'SHIFT', 'BEDTIME', 'WAKETIME', 'LATENCY', 'RLS1', 'RLS2',
    'RLS3', 'SVS1', 'SVS2', 'NAPS', 'HEADACHE', 'AWAKENINGS', 'CAFFEINE', 'STOP1', 'STOP2',
    'STOP3', 'SLEEPTIME', 'SLEEPPARALYSIS', 'CC_SNORING_APNEA', 'CC_INSOMNIA', 'CC_SLEEPINESS',
    'CC_FATIGUE', 'CC_RESTLESS_LEGS', 'CC_PARASOMNIA', 'CC_PAP_THERAPY', 'CC_HEADACHE',
    'CC_DRY_MOUTH', 'CC_NOCTURIA', 'CC_REFERRAL', 'CC_OTHER', 'ESS_comp', 'ISI_comp',
    'FOSQ_total', 'general_productivity_score', 'vigilance_score', 'social_outcome_score',
    'activity_level_score', 'intimacy_score',
]

OUTCOMES = {
    "cms": "adherence_flag",
    "1yr_any": "out_anyuse_d330_360",
    "1yr_2h": "out_ge2h_d330_360_mean",
    "1yr_4h": "out_ge4h_d330_360_mean",
}

# (tag, anchor column, window length, include the 15k baseline features?)
CONFIGS: list[tuple[str, str, int, bool]] = [
    ("setup7",       "setup_dt",   7,  False),
    ("use7",         "first_used", 7,  False),
    ("setup14",      "setup_dt",   14, False),
    ("use14",        "first_used", 14, False),
    ("setup30",      "setup_dt",   30, False),
    ("use30",        "first_used", 30, False),
    ("setup7_full",  "setup_dt",   7,  True),
    ("use7_full",    "first_used", 7,  True),
]

FEAT_COLS = ["mean_hrs_night", "pct_nights_used", "pct_nights_ge4h", "mean_usage_used",
             "mean_leak95_lpm", "mean_p95_cmh2o", "mean_rahi", "p95_available"]

# Source units -> clinical units. The nightly export stores pressure in kPa and
# leak in L/s; both are converted once, in load_nights.
KPA_TO_CMH2O = 10.19716
LPS_TO_LPM = 60.0

# Date metadata / export artefacts, never predictors (mirrors run_overnight.DROP_COLS).
DROP_COLS = ("Unnamed: 0", "cpap_setup_date")


# ===========================================================================
# Cohort: reproduce the ins_15k split so rows line up with the stored parquets
# ===========================================================================
def load_cohort() -> pd.DataFrame:
    """final_v4 15k cohort in stored order: main rows then temporal rows.

    Reproduces v4_subsets.build(): temporal split at max(STUDY_DATE) - 6 months,
    then the questionnaire-complete gate. Verified row-for-row against the
    stored X/y parquets by `verify_alignment` below.
    """
    df = pd.read_csv(FULL17, low_memory=False)
    df["STUDY_DATE"] = pd.to_datetime(df["STUDY_DATE"])
    cutoff = df["STUDY_DATE"].max() - pd.DateOffset(months=6)
    main = df[df["STUDY_DATE"] < cutoff].dropna(subset=QUEST_COLS).copy()
    temp = df[df["STUDY_DATE"] >= cutoff].dropna(subset=QUEST_COLS).copy()
    main["split"], temp["split"] = "main", "temp"
    coh = pd.concat([main, temp], ignore_index=True)
    print(f"cohort: main={len(main):,} temp={len(temp):,} (cutoff {cutoff.date()})")

    dates = pd.read_csv(SETUP_DATES, usecols=["MRN", "setup_dt"])
    coh = coh.merge(dates, on="MRN", how="left", validate="one_to_one")
    coh["setup_dt"] = pd.to_datetime(coh["setup_dt"])
    if coh["setup_dt"].isna().any():
        raise ValueError(f"{coh['setup_dt'].isna().sum()} patients lack setup_dt")
    if coh["MRN"].duplicated().any():
        raise ValueError("duplicate MRN in cohort")
    return coh


def verify_alignment(coh: pd.DataFrame) -> None:
    """Fail loudly unless the reproduced cohort matches the stored ins_15k
    parquets row-for-row -- everything downstream depends on that ordering."""
    src = V4 / "ins_15k"
    for split, xf in (("main", "X_15k_ins.parquet"), ("temp", "X_15k_ins_temp.parquet")):
        want = coh[coh.split == split]
        got = pd.read_parquet(src / xf)
        if len(want) != len(got):
            raise ValueError(f"{split}: {len(want)} rows vs stored {len(got)}")
        for c in ("age", "BMI", "AHI", "setup_latency", "ESS_comp"):
            if not np.allclose(want[c].to_numpy(dtype=float),
                               got[c].to_numpy(dtype=float), equal_nan=True):
                raise ValueError(f"{split}: column {c} misaligned vs stored X")
        for okey, ycol in OUTCOMES.items():
            suffix = "_temp" if split == "temp" else ""
            y = pd.read_parquet(src / f"y_15k_ins_{okey}{suffix}.parquet").iloc[:, 0]
            if not np.array_equal(want[ycol].to_numpy(), np.asarray(y)):
                raise ValueError(f"{split}/{okey}: y misaligned vs stored parquet")
    print("alignment verified against final_v4/ins_15k (X columns + all 4 y)")


# ===========================================================================
# Per-night telemetry
# ===========================================================================
def scan_nights(coh: pd.DataFrame) -> pd.DataFrame:
    """One pass over the 42GB nightly CSV -> per-night rows for cohort patients,
    bounded to [setup_dt - 1, setup_dt + 400]. Duplicate patient-nights collapse
    via MAX(usage), with the companion metrics taken from that same row."""
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute("PRAGMA threads=8")
    con.execute("PRAGMA memory_limit='16GB'")
    con.register("cohort_df", coh[["MRN", "setup_dt"]])
    con.execute("CREATE TABLE c AS SELECT MRN, CAST(setup_dt AS DATE) setup FROM cohort_df")
    con.execute(f"""
    CREATE TABLE nights AS
    WITH raw AS (
        SELECT TRY_CAST(mrn AS BIGINT)              AS mrn,
               TRY_CAST(sess_dt AS DATE)            AS sess,
               TRY_CAST(usage_minutes AS DOUBLE)    AS usage,
               TRY_CAST(leak_95thpct AS DOUBLE)     AS leak95,
               TRY_CAST(pressure_95thpct AS DOUBLE) AS p95,
               TRY_CAST(ahi AS DOUBLE)              AS ahi
        FROM read_csv('{DAILY_SRC}', delim='^||^', header=TRUE, all_varchar=TRUE,
                      ignore_errors=TRUE, strict_mode=FALSE, null_padding=TRUE)
    )
    SELECT r.mrn, r.sess,
           MAX(r.usage)               AS usage,
           arg_max(r.leak95, r.usage) AS leak95,
           arg_max(r.p95,    r.usage) AS p95,
           arg_max(r.ahi,    r.usage) AS ahi
    FROM raw r JOIN c ON c.MRN = r.mrn
    WHERE r.sess IS NOT NULL
      AND r.sess BETWEEN c.setup AND c.setup + INTERVAL 400 DAY
    GROUP BY r.mrn, r.sess
    """)
    con.execute(f"COPY nights TO '{NIGHTS_CACHE.as_posix()}' (FORMAT PARQUET)")
    con.close()
    print(f"nights cached -> {NIGHTS_CACHE}")
    return pd.read_parquet(NIGHTS_CACHE)


def load_nights(coh: pd.DataFrame, rescan: bool) -> pd.DataFrame:
    n = scan_nights(coh) if (rescan or not NIGHTS_CACHE.exists()) else pd.read_parquet(NIGHTS_CACHE)
    n["sess"] = pd.to_datetime(n["sess"])
    # Day 0 is setup_dt everywhere, so nights before it are out of scope for every
    # window. Trimmed once here (not per-window) and defensively, so a cache built
    # with an earlier lower bound cannot leak a pre-setup night into first_used.
    n = n.merge(coh[["MRN", "setup_dt"]], left_on="mrn", right_on="MRN", how="inner")
    n_pre = int((n["sess"] < n["setup_dt"]).sum())
    n = n.loc[n["sess"] >= n["setup_dt"]].drop(columns=["MRN", "setup_dt"])
    missing = set(coh["MRN"]) - set(n["mrn"])
    if missing:
        raise ValueError(f"{len(missing)} cohort patients have no nightly telemetry")

    # --- source-data corrections, applied once so every window inherits them ---
    # 1. Units. `pressure_95thpct` is stored in kPa and `leak_95thpct` in L/s, not
    #    the clinical cmH2O / L/min. Verified against the devices' own settings:
    #    on auto-titrating nights 81.7% of converted p95 values fall inside
    #    [min_pressure, max_pressure] (which ARE in cmH2O) versus 0% unconverted,
    #    and the converted medians -- 8.0 cmH2O, 9.6 L/min -- are textbook.
    #    XGBoost is invariant to this rescaling; it is done for interpretability
    #    of the SHAP plots and anything reported downstream.
    n["p95"] = n["p95"] * KPA_TO_CMH2O
    n["leak95"] = n["leak95"] * LPS_TO_LPM
    # 2. A used night reporting exactly 0 pressure is a fixed-pressure-device
    #    sentinel (no 95th percentile to report), not a delivered pressure of
    #    zero, which is impossible while on therapy. NaN it, as the existing
    #    pipeline does for negative desaturation indices.
    sentinel = (n["usage"] > 0) & (n["p95"] == 0)
    n.loc[sentinel, "p95"] = np.nan

    print(f"nights: {len(n):,} rows, {n['mrn'].nunique():,} patients "
          f"({n_pre} pre-setup nights dropped, "
          f"{int(sentinel.sum()):,} zero-pressure sentinels -> NaN)")
    return n


def add_first_used(coh: pd.DataFrame, nights: pd.DataFrame) -> pd.DataFrame:
    """Day 0 for the 'regardless of setup date' windows = the first night the
    patient actually used the device. NOT `first_session_date` from
    study_setup_dates_clean.csv -- that is the first session RECORD, which
    includes nights the device logged usage=0 and so equals the first USED
    night for only 80.8% of this cohort."""
    first_used = nights.loc[nights.usage > 0].groupby("mrn")["sess"].min().rename("first_used")
    coh = coh.join(first_used, on="MRN")
    if coh["first_used"].isna().any():
        raise ValueError(f"{coh['first_used'].isna().sum()} patients never used the device")
    lag = (coh["first_used"] - coh["setup_dt"]).dt.days
    if (lag < 0).any():
        raise ValueError(f"{(lag < 0).sum()} patients used the device before setup_dt")
    print(f"first_used - setup_dt: median {lag.median():.0f}d, >7d for "
          f"{(lag > 7).sum():,} ({100 * (lag > 7).mean():.1f}%)")
    return coh


# ===========================================================================
# Window features
# ===========================================================================
def window_features(coh: pd.DataFrame, nights: pd.DataFrame, anchor: str, n_days: int
                    ) -> pd.DataFrame:
    """The 8 telemetry features over [anchor, anchor + n_days - 1], indexed by
    MRN and reindexed onto the cohort so row order is preserved exactly."""
    w = nights.merge(coh[["MRN", anchor]], left_on="mrn", right_on="MRN", how="inner")
    off = (w["sess"] - w[anchor]).dt.days
    w = w.loc[(off >= 0) & (off < n_days)]

    used = w.loc[w.usage > 0]
    g_used = used.groupby("mrn")
    idx = coh["MRN"].to_numpy()

    total_min = g_used["usage"].sum().reindex(idx).fillna(0.0)
    n_used = g_used.size().reindex(idx).fillna(0).astype(int)
    n_ge4h = used.loc[used.usage >= 240].groupby("mrn").size().reindex(idx).fillna(0).astype(int)

    # Quality metrics: mean over used nights; NaN when the window has none.
    # p95 additionally skips used nights whose device reported no pressure.
    mean_leak = g_used["leak95"].mean().reindex(idx)
    mean_rahi = g_used["ahi"].mean().reindex(idx)
    mean_p95 = g_used["p95"].mean().reindex(idx)
    n_p95 = used.loc[used.p95.notna()].groupby("mrn").size().reindex(idx).fillna(0).astype(int)

    out = pd.DataFrame({
        "mean_hrs_night": (total_min / n_days / 60.0).to_numpy(),
        "pct_nights_used": (n_used / n_days * 100.0).to_numpy(),
        "pct_nights_ge4h": (n_ge4h / n_days * 100.0).to_numpy(),
        "mean_usage_used": np.where(n_used > 0, total_min / n_used.replace(0, np.nan), np.nan),
        "mean_leak95_lpm": mean_leak.to_numpy(),
        "mean_p95_cmh2o": mean_p95.to_numpy(),
        "mean_rahi": mean_rahi.to_numpy(),
        "p95_available": (n_p95 > 0).astype(float).to_numpy(),
    })
    if list(out.columns) != FEAT_COLS:
        raise ValueError("feature column order drifted from FEAT_COLS")
    return out


# ===========================================================================
# Emit
# ===========================================================================
def write_config(tag: str, anchor: str, n_days: int, with_baseline: bool,
                 coh: pd.DataFrame, nights: pd.DataFrame) -> dict:
    feats = window_features(coh, nights, anchor, n_days)

    if with_baseline:
        # Baseline = the stored 15k feature set, minus date metadata. Columns are
        # taken from the stored parquet but values from the cohort frame (same
        # rows, same order, verified by verify_alignment) so nothing is re-derived.
        stored = pd.read_parquet(V4 / "ins_15k" / "X_15k_ins.parquet")
        base = coh[list(stored.columns)].reset_index(drop=True)
        base = base.drop(columns=[c for c in DROP_COLS if c in base.columns])
        X = pd.concat([base, feats], axis=1)
    else:
        X = feats

    outdir = OUT_ROOT / tag
    outdir.mkdir(parents=True, exist_ok=True)
    is_main = (coh["split"] == "main").to_numpy()

    for split, mask, suffix in (("main", is_main, ""), ("temp", ~is_main, "_temp")):
        X.loc[mask].reset_index(drop=True).to_parquet(outdir / f"X_{tag}{suffix}.parquet",
                                                      index=False)
        for okey, ycol in OUTCOMES.items():
            (coh.loc[mask, ycol].reset_index(drop=True).to_frame()
             .to_parquet(outdir / f"y_{tag}_{okey}{suffix}.parquet", index=False))

    n_main = int(is_main.sum())
    zero_used = float((feats["mean_usage_used"].isna())[is_main].mean() * 100)
    print(f"  {tag:14s} X={X.shape[1]:3d} feats  main={n_main:,} temp={len(coh) - n_main:,}"
          f"  | 0-used-night rows: {zero_used:.1f}%")
    return {"tag": tag, "anchor": anchor, "n_days": n_days, "with_baseline": with_baseline,
            "n_features": int(X.shape[1]), "n_main": n_main, "n_temp": int(len(coh) - n_main),
            "pct_rows_zero_used_nights": round(zero_used, 2)}


def validate_written(coh: pd.DataFrame, nights: pd.DataFrame) -> None:
    """Re-read what was actually written and prove it is non-degenerate.

    Guards two failure modes that would otherwise reach training silently: a
    feature block that is all-zero/all-NaN (an empty window join), and the
    telemetry block in a *_full config drifting from its standalone twin.
    """
    is_main = (coh["split"] == "main").to_numpy()
    for tag, anchor, n_days, with_baseline in CONFIGS:
        X = pd.read_parquet(OUT_ROOT / tag / f"X_{tag}.parquet")
        Xt = pd.read_parquet(OUT_ROOT / tag / f"X_{tag}_temp.parquet")
        if len(X) != int(is_main.sum()) or len(Xt) != int((~is_main).sum()):
            raise ValueError(f"{tag}: row counts do not match the cohort split")
        if list(X.columns)[-len(FEAT_COLS):] != FEAT_COLS:
            raise ValueError(f"{tag}: telemetry columns missing or out of order")
        for c in ("mean_hrs_night", "pct_nights_used", "pct_nights_ge4h"):
            if not np.isfinite(X[c]).all():
                raise ValueError(f"{tag}/{c}: exposure metric must never be NaN")
            # A 1-night 'of use' window is 100% used for every patient by
            # construction, so constancy there is expected rather than the
            # empty-join symptom the zero-variance guard is looking for.
            if c == "pct_nights_used" and anchor == "first_used" and n_days == 1:
                if not (X[c] == 100.0).all():
                    raise ValueError(f"{tag}/{c}: 1-night use window must be 100% used")
                continue
            if X[c].std() == 0:
                raise ValueError(f"{tag}/{c}: zero variance -- window join produced nothing")
        if X["pct_nights_used"].mean() <= 0:
            raise ValueError(f"{tag}: no patient used the device in the window")
        if anchor == "first_used" and X["mean_usage_used"].isna().any():
            raise ValueError(f"{tag}: 'of use' window must contain >=1 used night per patient")

        # the *_full telemetry block must be byte-identical to its standalone twin
        if with_baseline:
            twin = tag.replace("_full", "")
            T = pd.read_parquet(OUT_ROOT / twin / f"X_{twin}.parquet")
            if not X[FEAT_COLS].equals(T[FEAT_COLS]):
                raise ValueError(f"{tag}: telemetry block differs from {twin}")
    print(f"validated: {len(CONFIGS)}/{len(CONFIGS)} configs non-degenerate, "
          f"telemetry blocks consistent")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rescan", action="store_true",
                    help="re-read the 42GB nightly CSV instead of the cached parquet")
    args = ap.parse_args()

    coh = load_cohort()
    verify_alignment(coh)
    nights = load_nights(coh, args.rescan)
    coh = add_first_used(coh, nights)

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    # MRN <-> row_id map, so predictions can be traced back to patients later.
    (coh[["MRN", "split", "setup_dt", "first_used"]]
     .to_csv(OUT_ROOT / "_cohort_row_map.csv", index=False))

    print("writing configs:")
    manifest = [write_config(t, a, n, b, coh, nights) for t, a, n, b in CONFIGS]
    pd.DataFrame(manifest).to_csv(OUT_ROOT / "_manifest.csv", index=False)
    validate_written(coh, nights)
    print(f"\ndone -> {OUT_ROOT}")


if __name__ == "__main__":
    main()
