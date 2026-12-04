"""Build the day-by-day early-CPAP feature sets for the final_v4 15k cohort.

Question: how quickly does long-term-adherence predictability accrue over the
very first week of PAP telemetry? `build_early_cpap_features.py` answered this at
7 / 14 / 30 days; this module fills in the interior of that first week with a
cumulative window that grows one night at a time.

28 configurations = 7 window lengths x 2 anchors x 2 feature blocks:

    setup1 .. setup7            window = days 1..N counted from setup_dt
    use1   .. use7              window = days 1..N counted from the first night
                                the patient actually used the device (usage>0)
    setup1_full .. setup7_full  the same windows PLUS the full 15k baseline
    use1_full   .. use7_full    feature set (EHR + sleep study + questionnaire)

Windows are CUMULATIVE, not per-day slices: `setup3` covers nights 1-3, not
night 3 alone. So `setup7` / `use7` / `setup7_full` / `use7_full` are exactly
the configurations `build_early_cpap_features.py` already wrote, which makes them a
free end-to-end reproducibility check -- `cross_check_vs_earlycpap` below
asserts the four shared tags come out byte-identical to the stored originals.

Cohort, window features, unit corrections, and the p95 sentinel rule are all
`build_earlycpap_v4` unchanged (imported, not re-implemented), so every window
here is directly comparable with the existing 7/14/30-day results.

Two features degenerate at N=1 and are kept anyway, so the feature matrix is
identical across all seven window lengths and the AUC curve compares like with
like: for the `use*` anchor `pct_nights_used` is 100 for every patient (day 0
of use is a used night by definition), and `mean_hrs_night` is then just
`mean_usage_used / 60`. XGBoost never splits on a constant, so neither costs
anything; the validator's zero-variance guard is exempted for that one case.

Reads the nightly telemetry from the cache `build_early_cpap_features.py` already
built, so the 42GB source CSV is never touched. Run that script with --rescan
first if the cache is missing.

Run under conda env `myenv2` (pyarrow 21, duckdb).

    python -m phase2_adherence_prediction.build_daily_cpap_features
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

import phase2_adherence_prediction.build_early_cpap_features as bec

OUT_ROOT = Path(__file__).resolve().parents[1] / Path("data/final_v4_daybyday")
EARLYCPAP_ROOT = Path(__file__).resolve().parents[1] / Path("data/final_v4_earlycpap")

DAYS = range(1, 8)

# Telemetry-only first, so a partial build still yields the primary curve.
CONFIGS: list[tuple[str, str, int, bool]] = (
    [(f"setup{n}", "setup_dt", n, False) for n in DAYS]
    + [(f"use{n}", "first_used", n, False) for n in DAYS]
    + [(f"setup{n}_full", "setup_dt", n, True) for n in DAYS]
    + [(f"use{n}_full", "first_used", n, True) for n in DAYS]
)

# Tags whose window is identical to one build_earlycpap_v4 already wrote.
SHARED_TAGS = ("setup7", "use7", "setup7_full", "use7_full")


def cross_check_vs_earlycpap() -> None:
    """The 7-day tags must reproduce the stored early-CPAP feature sets exactly.

    Same cohort, same nights cache, same window code -- so any difference means
    something drifted, and the day-7 end of the new curve would silently stop
    being comparable with the published 7/14/30-day numbers.
    """
    for tag in SHARED_TAGS:
        for suffix in ("", "_temp"):
            new = pd.read_parquet(OUT_ROOT / tag / f"X_{tag}{suffix}.parquet")
            old = pd.read_parquet(EARLYCPAP_ROOT / tag / f"X_{tag}{suffix}.parquet")
            if not new.equals(old):
                raise ValueError(f"{tag}{suffix}: X differs from final_v4_earlycpap")
            for okey in bec.OUTCOMES:
                yn = pd.read_parquet(OUT_ROOT / tag / f"y_{tag}_{okey}{suffix}.parquet")
                yo = pd.read_parquet(EARLYCPAP_ROOT / tag / f"y_{tag}_{okey}{suffix}.parquet")
                if not yn.equals(yo):
                    raise ValueError(f"{tag}/{okey}{suffix}: y differs from final_v4_earlycpap")
    print(f"cross-check: {len(SHARED_TAGS)}/{len(SHARED_TAGS)} shared 7-day tags "
          f"byte-identical to final_v4_earlycpap")


def main() -> None:
    if not bec.NIGHTS_CACHE.exists():
        raise SystemExit(
            f"nightly telemetry cache missing: {bec.NIGHTS_CACHE}\n"
            "run `python -m phase2_adherence_prediction.build_early_cpap_features --rescan` first")

    coh = bec.load_cohort()
    bec.verify_alignment(coh)
    nights = bec.load_nights(coh, rescan=False)
    coh = bec.add_first_used(coh, nights)

    # Emit into the day-by-day root; the nights cache stays where it is so the
    # 42GB rescan is never repeated and the two builds share one source of truth.
    bec.OUT_ROOT = OUT_ROOT
    bec.CONFIGS = CONFIGS

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    (coh[["MRN", "split", "setup_dt", "first_used"]]
     .to_csv(OUT_ROOT / "_cohort_row_map.csv", index=False))

    print(f"writing {len(CONFIGS)} configs:")
    manifest = [bec.write_config(t, a, n, b, coh, nights) for t, a, n, b in CONFIGS]
    pd.DataFrame(manifest).to_csv(OUT_ROOT / "_manifest.csv", index=False)
    bec.validate_written(coh, nights)
    cross_check_vs_earlycpap()
    print(f"\ndone -> {OUT_ROOT}")


if __name__ == "__main__":
    main()
