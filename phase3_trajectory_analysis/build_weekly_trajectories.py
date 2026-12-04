"""Build the 52-week use-anchored PAP usage trajectory matrix for the final_v4 74k cohort.

Question: what distinct patterns does a year of daily PAP usage fall into, and can
they be predicted? This script produces the input for the group-based trajectory
models (GBTM); the fitting happens in R (`phase3_trajectory_analysis/fit_latent_trajectories.R`).

TWO SERIES per patient-week, both defined for every week of the grid:

    mean_hrs_night    total usage minutes in the week / 7 / 60
    pct_nights_used   nights with usage > 0, as a percent of 7

They are modelled jointly because they move in OPPOSITE directions in this cohort
(over 52 weeks, among patients still transmitting, nights-used falls 71% -> 58%
while hours-on-used-nights rises 5.02 -> 6.00), so a single mean-hours series is
flat all year and hides the entire phenomenon.

CAVEAT on this pair, found 2026-07-28: mean_hrs_night and pct_nights_used correlate
r = 0.950 at the patient level -- close to modelling one dimension twice, and the
likely cause of the K=4 identification failure in the multi-trajectory arm. The
better-conditioned pair is (pct_nights_used, hrs_when_used), r = 0.701, which is a
pure reparameterisation since mean_hrs = pct/100 * hrs_when_used.

An earlier version of this file claimed hrs_when_used could not be modelled because
its missingness was MNAR. That was WRONG. It is undefined exactly when
pct_nights_used = 0; if pct_nights_used is modelled jointly and observed, the
missingness is a deterministic function of observed data, i.e. MAR, and
likelihood-based estimation handles it. The genuine caveat is interpretational: for
a collapsing class the hrs_when_used curve at late weeks is estimated from the
minority still using, so its composition shifts over time (within-class
survivorship) -- a while-on-treatment estimand, not a validity failure.

Also emitted, descriptive only, never modelled:
    hrs_when_used   mean hours on nights actually used (NaN if no used night)
    sd_used_hrs     night-to-night SD of duration over USED nights (NaN if <2)

MISSING WEEK -> 0, and that is substantive, not a convenience:
  * Non-use nights ARE recorded by the device (40.5% of nightly rows have
    usage_minutes = 0; 96% of patients have at least one), so a *present* row with
    usage 0 means the device was there and unused.
  * There is no administrative censoring. Every patient in the cohort has >= 383
    days of calendar time between setup_dt and the extract (median 1,619), and
    last-session dates do not pile up at the extract boundary. An absent row means
    the device stopped transmitting, i.e. therapy was abandoned.
  * The absence is terminal, not sporadic: 77.6% of patients have zero interior
    gaps, median interior gap 0 weeks, p90 = 2.
  * It matches the project's own outcome convention -- out_anyuse_d330_360 is 0 for
    100.0% of patients whose transmission stopped before day 330.

A per-week `transmitting` flag is emitted alongside so the pause-versus-quit
distinction (25.9% of observed weeks are "device present, zero used nights", and
96.4% of those are followed by more transmission) can be DESCRIBED per class
without being modelled.

ANCHOR = first night of actual usage, not setup_dt. Setup-anchored week 0 has only
81% coverage and 5.12 rows/patient-week versus ~6.95 from week 2 on, because ~25%
of patients do not start within 7 days of setup. Same anchor gotcha documented in
build_earlycpap_v4.add_first_used.

Rows are the final_v4 ins_74k cohort (74,462 main + 5,013 temporal) in its exact
stored order, verified against the stored parquets, then filtered to those with a
full 52 weeks of use-anchored calendar time available.

Run under conda env `myenv2` (pyarrow 21, duckdb 1.2.1).

    python -m phase3_trajectory_analysis.build_weekly_trajectories
    python -m phase3_trajectory_analysis.build_weekly_trajectories --rescan   # re-read the 42GB nightly CSV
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
OUT_ROOT = Path(__file__).resolve().parents[1] / Path("data/final_v4_traj")
NIGHTS_CACHE = OUT_ROOT / "_traj_nights_74k.parquet"

N_WEEKS = 52
WINDOW_DAYS = N_WEEKS * 7  # 364

# A patient whose first use comes more than a year after setup is not an incident
# PAP start: setup_dt is frequently a re-registration date rather than a true
# initiation (the same reason final_v4 already excludes setup_latency > 1095), and
# a device untouched for over a year has no interpretable "week 0". Excluded as a
# substantive rule, not a computational one -- it costs 2 patients here.
MAX_FIRST_USE_LAG = 366

# The nightly scan is bounded relative to setup_dt, but the trajectory window is
# anchored on first_used. The bound is chosen to accommodate the exclusion rule
# above, never the other way round; the assertion enforces that direction.
SCAN_BOUND_DAYS = 730
assert SCAN_BOUND_DAYS >= MAX_FIRST_USE_LAG + WINDOW_DAYS - 1, (
    "scan bound would truncate the window of a patient the exclusion rule keeps")

# Design B (30-day landmark): weeks before this are dropped, so the trajectory
# shares no nights with a first-30-days predictor block. The calendar span stays
# year 1 -- weeks START_WEEK..51 -- rather than sliding past it. Set via --start-week.
START_WEEK = 0

# ---------------------------------------------------------------------------
# Cohort: reproduce the ins_74k split so rows line up with the stored parquets
# ---------------------------------------------------------------------------
# ins_74k is the questionnaire-OPTIONAL family: the full-17 universe split at
# max(STUDY_DATE) - 6 months, with no questionnaire-completeness gate (that gate is
# what produces the 15k family). Reproduced from analyses/create_subsets_ins.ipynb.
DROP_COLS = ("Unnamed: 0", "cpap_setup_date")


def load_cohort() -> pd.DataFrame:
    """final_v4 74k cohort in stored order: main rows then temporal rows."""
    df = pd.read_csv(FULL17, low_memory=False)
    df["STUDY_DATE"] = pd.to_datetime(df["STUDY_DATE"])
    cutoff = df["STUDY_DATE"].max() - pd.DateOffset(months=6)
    main = df[df["STUDY_DATE"] < cutoff].copy()
    temp = df[df["STUDY_DATE"] >= cutoff].copy()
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
    """Fail loudly unless the reproduced cohort matches the stored ins_74k parquets
    row-for-row -- the row_id written to the map is a position in those files."""
    src = V4 / "ins_74k"
    for split, xf in (("main", "X_74k_ins.parquet"), ("temp", "X_74k_ins_temp.parquet")):
        want = coh[coh.split == split]
        got = pd.read_parquet(src / xf)
        if len(want) != len(got):
            raise ValueError(f"{split}: {len(want)} rows vs stored {len(got)}")
        for c in ("age", "BMI", "AHI", "setup_latency"):
            if not np.allclose(want[c].to_numpy(dtype=float),
                               got[c].to_numpy(dtype=float), equal_nan=True):
                raise ValueError(f"{split}: column {c} misaligned vs stored X")
    print("alignment verified against final_v4/ins_74k (X columns)")


# ---------------------------------------------------------------------------
# Per-night telemetry
# ---------------------------------------------------------------------------
def scan_nights(coh: pd.DataFrame) -> None:
    """One pass over the 42GB nightly CSV -> per-night rows for cohort patients,
    bounded to [setup_dt, setup_dt + SCAN_BOUND_DAYS]. Duplicate patient-nights
    collapse via MAX(usage), matching build_earlycpap_v4.scan_nights.

    Only `usage` is carried: the trajectory series are exposure metrics. The
    therapy-quality columns (leak/pressure/residual AHI) are deliberately not
    cached here -- build_earlycpap_v4 already has them for the 15k cohort, and
    carrying them for 74k patients over 730 days triples the cache for no use.
    """
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute("PRAGMA threads=8")
    con.execute("PRAGMA memory_limit='16GB'")
    con.register("cohort_df", coh[["MRN", "setup_dt"]])
    con.execute("CREATE TABLE c AS SELECT MRN, CAST(setup_dt AS DATE) setup FROM cohort_df")
    con.execute(f"""
    CREATE TABLE nights AS
    WITH raw AS (
        SELECT TRY_CAST(mrn AS BIGINT)           AS mrn,
               TRY_CAST(sess_dt AS DATE)         AS sess,
               TRY_CAST(usage_minutes AS DOUBLE) AS usage
        FROM read_csv('{DAILY_SRC}', delim='^||^', header=TRUE, all_varchar=TRUE,
                      ignore_errors=TRUE, strict_mode=FALSE, null_padding=TRUE)
    )
    SELECT r.mrn, r.sess, MAX(r.usage) AS usage
    FROM raw r JOIN c ON c.MRN = r.mrn
    WHERE r.sess IS NOT NULL
      AND r.sess BETWEEN c.setup AND c.setup + INTERVAL {SCAN_BOUND_DAYS} DAY
    GROUP BY r.mrn, r.sess
    """)
    n_rows, n_pat = con.execute(
        "SELECT COUNT(*), COUNT(DISTINCT mrn) FROM nights").fetchone()
    con.execute(f"COPY nights TO '{NIGHTS_CACHE.as_posix()}' (FORMAT PARQUET)")
    con.close()
    print(f"nights cached -> {NIGHTS_CACHE}  ({n_rows:,} rows, {n_pat:,} patients)")


def ensure_nights(coh: pd.DataFrame, rescan: bool) -> None:
    if rescan or not NIGHTS_CACHE.exists():
        scan_nights(coh)
    else:
        print(f"reusing cached nights -> {NIGHTS_CACHE}")


# ---------------------------------------------------------------------------
# Anchor + eligibility
# ---------------------------------------------------------------------------
def build_anchor(con: duckdb.DuckDBPyConnection, coh: pd.DataFrame) -> pd.DataFrame:
    """first_used = first night with usage > 0 at or after setup_dt, plus the
    eligibility flags for a full 52-week use-anchored window."""
    con.register("cohort_df", coh[["MRN", "setup_dt", "split"]])
    con.execute("""
        CREATE OR REPLACE TABLE coh AS
        SELECT MRN, CAST(setup_dt AS DATE) AS setup, split FROM cohort_df
    """)
    fu = con.execute("""
        SELECT c.MRN, MIN(n.sess) AS first_used
        FROM coh c JOIN nights n ON n.mrn = c.MRN
        WHERE n.usage > 0 AND n.sess >= c.setup
        GROUP BY c.MRN
    """).df()
    a = coh[["MRN", "setup_dt", "split"]].merge(fu, on="MRN", how="left")
    a["first_used"] = pd.to_datetime(a["first_used"])

    extract = pd.to_datetime(con.execute("SELECT MAX(sess) FROM nights").fetchone()[0])
    print(f"extract date (max sess_dt in scan): {extract.date()}")

    a["lag_days"] = (a["first_used"] - a["setup_dt"]).dt.days
    a["has_use"] = a["first_used"].notna()
    # E2: a full 52 weeks of calendar time exists after first use (no censoring).
    a["has_calendar"] = (a["first_used"] + pd.Timedelta(days=WINDOW_DAYS - 1)) <= extract
    # E3: first use within a year of setup -- an incident start (see MAX_FIRST_USE_LAG).
    a["incident"] = a["lag_days"] <= MAX_FIRST_USE_LAG
    a["eligible"] = a["has_use"] & a["has_calendar"] & a["incident"]
    return a


def report_funnel(a: pd.DataFrame) -> None:
    n = len(a)
    print("\neligibility funnel (74k cohort -> 52-week use-anchored trajectory):")
    print(f"  cohort                              {n:,}")
    print(f"  - no used night in scan window      {int((~a.has_use).sum()):,}")
    print(f"  - <52wk calendar time after 1st use {int((a.has_use & ~a.has_calendar).sum()):,}")
    print(f"  - first use >{MAX_FIRST_USE_LAG}d after setup      "
          f"{int((a.has_use & a.has_calendar & ~a.incident).sum()):,}")
    print(f"  = eligible                          {int(a.eligible.sum()):,} "
          f"({a.eligible.mean() * 100:.1f}%)")
    by = a.groupby("split")["eligible"].agg(["sum", "size", "mean"])
    for split, r in by.iterrows():
        print(f"      {split}: {int(r['sum']):,}/{int(r['size']):,} ({r['mean'] * 100:.1f}%)")
    lag = a.loc[a.has_use, "lag_days"]
    print(f"  first_used - setup_dt: median {lag.median():.0f}d, "
          f">7d for {(lag > 7).mean() * 100:.1f}%, >30d for {(lag > 30).mean() * 100:.1f}%")
    # The scan bound must never be the thing that decides eligibility -- if any
    # patient the rules keep would need nights past it, the cache is short.
    reach = a.loc[a.eligible, "lag_days"].max() + WINDOW_DAYS - 1
    if reach > SCAN_BOUND_DAYS:
        raise ValueError(f"an eligible patient needs day {reach} but the cache stops at "
                         f"{SCAN_BOUND_DAYS} -- raise SCAN_BOUND_DAYS and rerun --rescan")
    print(f"  scan reach check: furthest eligible night = day {reach} "
          f"of {SCAN_BOUND_DAYS} cached")


# ---------------------------------------------------------------------------
# Weekly grid
# ---------------------------------------------------------------------------
def weekly_grid(con: duckdb.DuckDBPyConnection, elig: pd.DataFrame) -> pd.DataFrame:
    """Long-format patient x 52-week grid, missing weeks materialised as zeros.

    Exposure metrics divide by 7, not by the number of recorded nights: a night the
    device did not report is a night the patient did not use it. Same convention as
    build_earlycpap_v4.window_features. Partial weeks are rare anyway -- 96.6% of
    observed patient-weeks carry all 7 nights.
    """
    con.register("elig_df", elig[["traj_id", "MRN", "first_used"]])
    con.execute("""
        CREATE OR REPLACE TABLE e AS
        SELECT traj_id, MRN, CAST(first_used AS DATE) AS fu FROM elig_df
    """)
    obs = con.execute(f"""
        SELECT e.traj_id,
               date_diff('day', e.fu, n.sess) // 7            AS wk,
               SUM(n.usage)                                   AS tot_min,
               SUM(CASE WHEN n.usage > 0 THEN 1 ELSE 0 END)   AS n_used,
               COUNT(*)                                       AS n_rec,
               -- Sum of squared nightly hours, so SD over all 7 nights (counting
               -- unrecorded nights as 0 usage) can be reconstructed in pandas from
               -- sums alone. Computing stddev here instead would silently divide by
               -- the number of RECORDED nights, contradicting the /7 convention
               -- mean_hrs_night uses and making the mean and SD inconsistent.
               SUM(POWER(n.usage / 60.0, 2))                  AS sum_sq_hrs,
               -- Night-to-night variability of DURATION, over used nights only.
               -- Descriptive, never modelled. Deliberately not the SD over all 7
               -- nights: that is an inverted-U function of how many nights were
               -- used (mean SD by nights-used = 0.00, 1.22, 1.94, 2.40, 2.67,
               -- 2.72, 2.44, 1.37 for k=0..7), so it mostly re-expresses the
               -- on/off pattern that pct_nights_used already carries. Restricted
               -- to used nights it is near-independent of it (r = -0.05) and
               -- measures what a clinician means by usage variability.
               stddev_samp(CASE WHEN n.usage > 0 THEN n.usage / 60.0 END)
                                                              AS sd_used_hrs
        FROM e JOIN nights n ON n.mrn = e.MRN
        WHERE n.sess >= e.fu + INTERVAL {START_WEEK * 7} DAY
          AND n.sess < e.fu + INTERVAL {WINDOW_DAYS} DAY
        GROUP BY 1, 2
    """).df()
    print(f"observed patient-weeks: {len(obs):,}")
    obs[["traj_id", "wk"]] = obs[["traj_id", "wk"]].astype("int64")

    full = pd.MultiIndex.from_product(
        [elig["traj_id"].to_numpy(), np.arange(START_WEEK, N_WEEKS)], names=["traj_id", "wk"]
    ).to_frame(index=False)
    g = full.merge(obs, on=["traj_id", "wk"], how="left")

    g["transmitting"] = g["n_rec"].notna().astype("int8")
    g[["tot_min", "n_used", "n_rec", "sum_sq_hrs"]] = (
        g[["tot_min", "n_used", "n_rec", "sum_sq_hrs"]].fillna(0.0))
    # sd_used_hrs stays NaN where it is undefined (<2 used nights) -- it is a
    # descriptive, so a missing value must read as "not measurable", not as 0.
    g["mean_hrs_night"] = g["tot_min"] / 7.0 / 60.0
    g["pct_nights_used"] = g["n_used"] / 7.0 * 100.0
    # SD over all 7 nights, unrecorded nights counted as 0 usage -- the same
    # denominator mean_hrs_night uses, so the pair (mean, sd) is internally
    # consistent. A non-transmitting week is 7 zeros: mean 0, sd 0.
    # Sample SD (n-1); the tiny-negative clip guards float error at var ~ 0.
    _var_pop = g["sum_sq_hrs"] / 7.0 - g["mean_hrs_night"] ** 2
    g["sd_all_hrs"] = np.sqrt(np.clip(_var_pop, 0.0, None) * 7.0 / 6.0)
    # Descriptive only -- NaN when the week has no used night, never modelled.
    g["hrs_when_used"] = np.where(g["n_used"] > 0, g["tot_min"] / g["n_used"] / 60.0, np.nan)

    miss = 1.0 - g["transmitting"].mean()
    print(f"grid: {len(g):,} patient-weeks  |  non-transmitting {miss * 100:.1f}%  |  "
          f"observed-but-zero-use "
          f"{((g.transmitting == 1) & (g.n_used == 0)).mean() * 100:.1f}%")
    return g[["traj_id", "wk", "mean_hrs_night", "pct_nights_used",
              "hrs_when_used", "sd_all_hrs", "sd_used_hrs", "transmitting", "n_rec"]]


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------
def validate(grid: pd.DataFrame, elig: pd.DataFrame) -> None:
    """Non-degeneracy gates, in the spirit of build_earlycpap_v4.validate_written.
    Every one of these guards a failure that would otherwise reach the GBTM fit
    silently and produce plausible-looking but wrong classes."""
    n_pat = len(elig)
    n_wk = N_WEEKS - START_WEEK
    if len(grid) != n_pat * n_wk:
        raise ValueError(f"grid has {len(grid):,} rows, expected {n_pat * n_wk:,}")
    if grid.groupby("traj_id").size().nunique() != 1:
        raise ValueError("ragged grid: patients have differing week counts")

    for c in ("mean_hrs_night", "pct_nights_used", "sd_all_hrs"):
        if not np.isfinite(grid[c]).all():
            raise ValueError(f"{c}: modelled series must never be NaN/inf")
    if grid["sd_all_hrs"].min() < 0 or grid["sd_all_hrs"].max() > 12:
        raise ValueError("sd_all_hrs outside [0, 12]")
    if grid["mean_hrs_night"].min() < 0 or grid["mean_hrs_night"].max() > 24:
        raise ValueError("mean_hrs_night outside [0, 24]")
    if grid["pct_nights_used"].min() < 0 or grid["pct_nights_used"].max() > 100:
        raise ValueError("pct_nights_used outside [0, 100]")

    # Week 0 contains first_used by construction, so every patient used >=1 night.
    # Only meaningful on the full grid: a landmark build starts after week 0, and a
    # patient who quits inside the landmark period legitimately has an all-zero series.
    if START_WEEK == 0:
        w0 = grid.loc[grid.wk == 0]
        if (w0["pct_nights_used"] <= 0).any():
            raise ValueError(f"{int((w0.pct_nights_used <= 0).sum())} patients have no used "
                             f"night in week 0 -- first_used anchor is wrong")
    else:
        allzero = grid.groupby("traj_id")["pct_nights_used"].max().eq(0).sum()
        print(f"  landmark build: {allzero:,} patients ({allzero / n_pat * 100:.1f}%) have "
              f"no used night from week {START_WEEK} on")

    # Zero variance in any week means the join produced nothing for that week.
    v = grid.groupby("wk")[["mean_hrs_night", "pct_nights_used"]].std()
    if (v <= 0).to_numpy().any():
        raise ValueError(f"zero-variance week(s): {v[(v <= 0).any(axis=1)].index.tolist()}")

    print(f"validated: {n_pat:,} patients x {n_wk} weeks, both series finite, "
          f"in range, non-degenerate")


def profile(grid: pd.DataFrame) -> pd.DataFrame:
    """Marginal weekly profile -- the sanity check against the 15k probe numbers."""
    p = grid.groupby("wk").agg(
        mean_hrs_night=("mean_hrs_night", "mean"),
        pct_nights_used=("pct_nights_used", "mean"),
        hrs_when_used=("hrs_when_used", "mean"),
        sd_all_hrs=("sd_all_hrs", "mean"),
        sd_used_hrs=("sd_used_hrs", "mean"),
        pct_transmitting=("transmitting", "mean"),
    )
    p["pct_transmitting"] *= 100
    print("\nmarginal weekly profile (missing weeks counted as 0):")
    show = [w for w in (0, 1, 2, 4, 8, 12, 26, 39, 51) if w in p.index]
    print(p.loc[show].round(2).to_string())
    return p


# ---------------------------------------------------------------------------
# Emit
# ---------------------------------------------------------------------------
def write(grid: pd.DataFrame, elig: pd.DataFrame, prof: pd.DataFrame) -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    sfx = f"_w{START_WEEK:02d}" if START_WEEK else ""

    grid.to_parquet(OUT_ROOT / f"traj_long_74k{sfx}.parquet", index=False)
    # R reads the parquet via arrow; the CSV is a dependency-free fallback.
    grid.to_csv(OUT_ROOT / f"traj_long_74k{sfx}.csv", index=False)

    for col, name in (("mean_hrs_night", "hrs"), ("pct_nights_used", "pct"),
                      ("transmitting", "transmit")):
        (grid.pivot(index="traj_id", columns="wk", values=col)
             .rename(columns=lambda w: f"w{w:02d}")
             .reset_index()
             .to_parquet(OUT_ROOT / f"traj_wide_{name}_74k{sfx}.parquet", index=False))

    elig.to_csv(OUT_ROOT / f"_traj_row_map{sfx}.csv", index=False)
    prof.to_csv(OUT_ROOT / f"_traj_weekly_profile{sfx}.csv")
    print(f"\nwritten -> {OUT_ROOT}")
    for f in sorted(OUT_ROOT.glob("traj_*")) + sorted(OUT_ROOT.glob("_traj_*")):
        print(f"  {f.name:34s} {f.stat().st_size / 1e6:8.1f} MB")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rescan", action="store_true",
                    help="re-read the 42GB nightly CSV instead of the cached parquet")
    ap.add_argument("--start-week", type=int, default=0,
                    help="drop weeks before this one (Design B landmark; 5 = from day 35)")
    args = ap.parse_args()
    global START_WEEK
    START_WEEK = args.start_week
    if not 0 <= START_WEEK < N_WEEKS:
        raise SystemExit(f"--start-week must be in [0, {N_WEEKS})")

    coh = load_cohort()
    verify_alignment(coh)
    ensure_nights(coh, args.rescan)

    con = duckdb.connect()
    con.execute("PRAGMA threads=8")
    con.execute("PRAGMA memory_limit='16GB'")
    con.execute(f"CREATE VIEW nights AS SELECT * FROM '{NIGHTS_CACHE.as_posix()}'")

    anchor = build_anchor(con, coh)
    report_funnel(anchor)

    # row_id = position within the stored ins_74k parquet for that split, so any
    # per-patient artifact can be traced back to the baseline feature matrix.
    anchor["row_id"] = anchor.groupby("split").cumcount()
    elig = anchor.loc[anchor.eligible].reset_index(drop=True).copy()
    elig["traj_id"] = np.arange(1, len(elig) + 1)  # lcmm needs a numeric subject id
    elig = elig[["traj_id", "MRN", "split", "row_id", "setup_dt", "first_used", "lag_days"]]

    grid = weekly_grid(con, elig)
    con.close()

    validate(grid, elig)
    prof = profile(grid)
    write(grid, elig, prof)


if __name__ == "__main__":
    main()
