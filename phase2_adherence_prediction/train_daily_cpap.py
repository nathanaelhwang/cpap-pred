"""Overnight training run: day-by-day accrual of early-CPAP predictive signal.

Fills in the interior of the first week left open by `train_early_cpap.py`,
which sampled it only at 7 / 14 / 30 days. 112 XGBoost models =
7 cumulative window lengths x 2 anchors x 2 feature blocks x 4 outcomes:

    telemetry only        setup1..setup7   use1..use7            (8 features)
    telemetry + baseline  setup1_full..setup7_full  use1_full..  (164 features)

Windows are cumulative (`setup3` = nights 1-3), so the day-7 tags are exactly the
configurations `train_early_cpap.py` already trained. Feature sets come from
`phase2_adherence_prediction/build_daily_cpap_features.py`, which asserts those four tags are byte-identical
to the stored early-CPAP ones; the pipeline below is `xgboost_pipeline.py` unchanged
and identically seeded, so the day-7 AUCs reproduce the published numbers and
anchor the new curve to them.

Models run telemetry-only first and in ascending window length, so a partial or
interrupted run still yields a complete prefix of the primary curve.

Every artifact is namespaced `dd_` and written under the day-by-day output tree,
so no existing deliverable -- including the main early-CPAP analysis this extends
-- is touched:

    models/cpap_usage/daybyday/
    results/tree-based/cpap_data/daybyday/{performance,predicted_proba,shap}/
    images/shap/cpap_data/daybyday/{outcome}/

    python -m phase2_adherence_prediction.train_daily_cpap --smoke    # fast end-to-end sanity run
    python -m phase2_adherence_prediction.train_daily_cpap            # full 112-model run (~19 h)
    python -m phase2_adherence_prediction.train_daily_cpap --resume   # skip already-trained models
    python -m phase2_adherence_prediction.train_daily_cpap --models setup3_1yr_4h

Model names are `{tag}_{outcome}` and carry NO `dd_` prefix -- `dd_` is applied
only to written artifact filenames.

READ THE CMS CAVEAT: `adherence_flag` is the CMS rule evaluated on the best
30-day window inside days 1-90, so every window here (days 1-7) sits inside a
candidate CMS window and shares nights with the outcome. All cms rows are
therefore flagged `partial` overlap, exactly as the 7/14-day rows were in the
main analysis. The d330-360 outcomes (1yr_any / 1yr_2h / 1yr_4h) share no nights
with any feature window and are the clean comparisons.
"""
from pathlib import Path

import pandas as pd

import phase2_adherence_prediction.xgboost_pipeline as ro

DATA_ROOT = Path(__file__).resolve().parents[1] / Path("data/final_v4_daybyday")
DD_RESULTS = ro.PROJ_ROOT / "results" / "tree-based" / "cpap_data" / "daybyday"

DAYS = range(1, 8)

# Ascending window length, telemetry-only before telemetry+baseline: an
# interrupted run then leaves a complete prefix of the primary curve rather
# than a scattered subset of it.
CONFIGS = (
    [f"{anchor}{n}" for n in DAYS for anchor in ("setup", "use")]
    + [f"{anchor}{n}_full" for n in DAYS for anchor in ("setup", "use")]
)

ro.DATA_ROOT = DATA_ROOT
ro.MODELS_DIR = ro.PROJ_ROOT / "models" / "cpap_usage" / "daybyday"
ro.PROBA_DIR = DD_RESULTS / "predicted_proba"
ro.PERF_DIR = DD_RESULTS / "performance"
ro.SHAP_DIR = DD_RESULTS / "shap"
ro.IMG_DIR = ro.PROJ_ROOT / "images" / "shap" / "cpap_data" / "daybyday"

ro.SUMMARY_NAME = "performance_summary_daybyday_v4.csv"
ro.ART_PREFIX = "dd_"
ro.FAMILIES = {tag: tag for tag in CONFIGS}
ro.X_TEMPLATE = "X_{tag}{suffix}.parquet"
ro.Y_TEMPLATE = "y_{tag}_{okey}{suffix}.parquet"
ro.MODELS = [(f"{tag}_{okey}", tag, okey, ycol)
             for tag in CONFIGS for okey, ycol in ro.OUTCOMES]
# smallest feature set x the fastest outcome -> quickest end-to-end exercise
ro.SMOKE_MODEL = "setup1_cms"


def annotate_cms_overlap() -> None:
    """Stamp the leakage caveat onto the summary so the CMS rows can never be
    read as clean predictive performance further down the line.

    Every window in this analysis is 1-7 nights inside days 1-90, i.e. inside a
    candidate CMS 30-day window -> `partial` for all of them, uniformly.
    """
    path = ro.PERF_DIR / ro.SUMMARY_NAME
    if not path.exists():
        return
    df = pd.read_csv(path)
    df["flag_cms_overlap"] = ["partial" if o == "cms" else "none" for o in df["outcome"]]
    df.to_csv(path, index=False)
    n = int((df["flag_cms_overlap"] == "partial").sum())
    ro.log.info("annotated %d CMS-overlap rows in %s", n, path.name)


def sort_beeswarms() -> None:
    """File the SHAP beeswarms into per-outcome subfolders, matching the layout
    of the main early-CPAP analysis (images/shap/cpap_data/{outcome}/).

    Driven off the model registry rather than filename parsing, and a no-op for
    models that have not run yet, so it is safe on a partial or resumed run.
    """
    moved = 0
    for name, _tag, okey, _ycol in ro.MODELS:
        src = ro.IMG_DIR / f"{ro.art(name)}_shap_beeswarm.png"
        if not src.exists():
            continue
        dest_dir = ro.IMG_DIR / okey
        dest_dir.mkdir(parents=True, exist_ok=True)
        src.replace(dest_dir / src.name)
        moved += 1
    if moved:
        ro.log.info("filed %d beeswarm PNGs into per-outcome subfolders", moved)


if __name__ == "__main__":
    # `finally`, so a Ctrl-C or hard kill can never leave the incrementally-written
    # summary holding unflagged CMS rows. Both steps re-derive their result from
    # what is on disk, so running them on a partial summary is safe.
    try:
        ro.main()
    finally:
        annotate_cms_overlap()
        sort_beeswarms()
