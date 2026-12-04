"""Overnight training run: early-CPAP-use telemetry as a predictor of long-term
adherence, on the unimputed final_v4 15k cohort.

32 XGBoost models = 8 feature configurations x 4 outcomes. Feature sets are built
by `phase2_adherence_prediction/build_early_cpap_features.py`; see that module for the window and feature
definitions. Everything downstream -- nested 5x5 CV with Optuna, median-of-fold
params refit, bootstrap 95% CIs, held-out test + external temporal evaluation,
SHAP tables and beeswarms -- is `xgboost_pipeline.py` unchanged, so results are
directly comparable with the existing v4 numbers.

    CPAP telemetry only          setup7  use7  setup14  use14  setup30  use30
    telemetry + 15k baseline     setup7_full  use7_full

The main-analysis predictor schema excludes `p95_available`. Artifacts retain the
`ec_` prefix under models/cpap_usage/main_analysis/ and
results/tree-based/cpap_data/main-analysis/{performance,predicted_proba,shap}/.
SHAP beeswarms use images/shap/cpap_data/{outcome}/. The performance summary and
progress record are written inside the main-analysis performance directory.

    python -m phase2_adherence_prediction.train_early_cpap --smoke    # fast end-to-end sanity run
    python -m phase2_adherence_prediction.train_early_cpap            # full 32-model run
    python -m phase2_adherence_prediction.train_early_cpap --resume   # skip already-trained models
    python -m phase2_adherence_prediction.train_early_cpap --models setup7_cms

Model names are `{tag}_{outcome}` and carry NO `ec_` prefix -- `ec_` is applied only
to written artifact filenames.

READ THE CMS CAVEAT: `adherence_flag` is the CMS rule evaluated on the best
30-day window inside days 1-90, so it shares nights with the telemetry windows.
Days 1-30 IS one of the candidate CMS windows, which makes the setup30/use30 x cms
pairing near-deterministic rather than predictive; the 7- and 14-day windows
overlap partially. The d330-360 outcomes (1yr_any / 1yr_2h / 1yr_4h) share no
nights with any feature window and are the clean comparisons. `flag_cms_overlap`
in the summary marks the affected rows.
"""
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

import phase2_adherence_prediction.xgboost_pipeline as ro

DATA_ROOT = Path(__file__).resolve().parents[1] / Path("data/final_v4_earlycpap")

# Feature configurations, in table order (see build_earlycpap_v4.CONFIGS).
CONFIGS = ["setup7", "use7", "setup14", "use14", "setup30", "use30",
           "setup7_full", "use7_full"]

# Telemetry windows that share nights with the CMS 90-day adherence definition.
# 30-day windows coincide exactly with a candidate CMS window -> "full" overlap.
CMS_OVERLAP = {"setup7": "partial", "use7": "partial",
               "setup14": "partial", "use14": "partial",
               "setup30": "full", "use30": "full",
               "setup7_full": "partial", "use7_full": "partial"}

def configure() -> None:
    """Select the existing main-analysis model and output namespaces."""
    result_root = ro.PROJ_ROOT / "results" / "tree-based" / "cpap_data" / "main-analysis"
    ro.DATA_ROOT = DATA_ROOT
    ro.MODELS_DIR = ro.PROJ_ROOT / "models" / "cpap_usage" / "main_analysis"
    ro.PROBA_DIR = result_root / "predicted_proba"
    ro.PERF_DIR = result_root / "performance"
    ro.SHAP_DIR = result_root / "shap"
    ro.IMG_DIR = ro.PROJ_ROOT / "images" / "shap" / "cpap_data"
    ro.SUMMARY_NAME = "performance_summary_earlycpap_v4.csv"
    ro.ART_PREFIX = "ec_"
    ro.FAMILIES = {tag: tag for tag in CONFIGS}
    ro.X_TEMPLATE = "X_{tag}{suffix}.parquet"
    ro.Y_TEMPLATE = "y_{tag}_{okey}{suffix}.parquet"
    ro.MODELS = [(f"{tag}_{okey}", tag, okey, ycol)
                 for tag in CONFIGS for okey, ycol in ro.OUTCOMES]
    # smallest feature set x the fastest outcome -> quickest end-to-end exercise
    ro.SMOKE_MODEL = "setup7_cms"


def load_and_encode(family: str) -> tuple[pd.DataFrame, pd.DataFrame, Path]:
    """Project the main-analysis predictors without availability or stored indices."""
    folder = ro.DATA_ROOT / ro.FAMILIES[family]
    frames = []
    for suffix in ("", "_temp"):
        path = folder / ro.X_TEMPLATE.format(tag=family, suffix=suffix)
        source = pq.ParquetFile(path)
        metadata = source.schema_arrow.pandas_metadata or {}
        index_columns = {
            column for column in metadata.get("index_columns", [])
            if isinstance(column, str)
        }
        excluded = {*ro.DROP_COLS, "p95_available", *index_columns}
        columns = [column for column in source.schema_arrow.names if column not in excluded]
        frame = source.read(columns=columns).to_pandas(ignore_metadata=True)
        frames.append(ro.clean_numeric(frame, family, suffix))
    categories = ro.build_onehot_categories(*frames)
    encoded = [ro.encode_features(frame, categories) for frame in frames]
    assert list(encoded[0].columns) == list(encoded[1].columns), "encoded columns misaligned"
    ro.log.info("cohort %s: X=%s X_temp=%s -> %d encoded features",
                family, frames[0].shape, frames[1].shape, encoded[0].shape[1])
    return encoded[0], encoded[1], folder


def annotate_cms_overlap() -> None:
    """Stamp the leakage caveat onto the summary so the CMS rows can never be
    read as clean predictive performance further down the line."""
    path = ro.PERF_DIR / ro.SUMMARY_NAME
    if not path.exists():
        return
    df = pd.read_csv(path)
    df["flag_cms_overlap"] = [
        CMS_OVERLAP.get(c, "") if o == "cms" else "none"
        for c, o in zip(df["cohort"], df["outcome"])
    ]
    df.to_csv(path, index=False)
    n = int((df["flag_cms_overlap"].isin(["full", "partial"])).sum())
    ro.log.info("annotated %d CMS-overlap rows in %s", n, path.name)


def sort_beeswarms() -> None:
    """File generated SHAP plots into the existing per-outcome directories."""
    for name, _tag, outcome, _ycol in ro.MODELS:
        source = ro.IMG_DIR / f"{ro.art(name)}_shap_beeswarm.png"
        if source.exists():
            destination = ro.IMG_DIR / outcome
            destination.mkdir(parents=True, exist_ok=True)
            source.replace(destination / source.name)


def main() -> None:
    configure()
    original_loader = ro.load_and_encode
    ro.load_and_encode = load_and_encode
    try:
        ro.main()
    finally:
        ro.load_and_encode = original_loader
        annotate_cms_overlap()
        sort_beeswarms()


if __name__ == "__main__":
    main()
