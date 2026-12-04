"""Exploratory Phase 2 models with first-use-relative days 331--360 outcomes.

Run with myenv2. Patient-level inputs/intermediates stay on the local data drive;
only aggregate reports are intended for review. Existing analyses are unchanged.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

import phase2_adherence_prediction.train_early_cpap as early
import phase2_adherence_prediction.xgboost_pipeline as ro


RUN_ID = "first_use_month12_20261121"
LOCAL_ROOT = Path(__file__).resolve().parents[1] / Path("data") / RUN_ID
RESULT_ROOT = ro.PROJ_ROOT / "results" / "exploratory" / RUN_ID
NIGHTS = Path(__file__).resolve().parents[1] / Path("data/final_v4_traj/_traj_nights_74k.parquet")
ROW_MAP = Path(__file__).resolve().parents[1] / Path("data/final_v4_earlycpap/_cohort_row_map.csv")
EARLY_ROOT = Path(__file__).resolve().parents[1] / Path("data/final_v4_earlycpap")
DAILY_ROOT = Path(__file__).resolve().parents[1] / Path("data/final_v4_daybyday")
CONFIGS = [f"use{day}" for day in (*range(1, 8), 14, 30)] + [
    f"use{day}_full" for day in range(1, 8)
]
OUTCOMES = [
    ("1yr_4h", "out_ge4h_firstuse_d331_360_mean"),
    ("1yr_2h", "out_ge2h_firstuse_d331_360_mean"),
    ("1yr_any", "out_anyuse_firstuse_d331_360"),
]


def build_labels(
    cohort: pd.DataFrame, nights_path: Path,
) -> tuple[pd.DataFrame, dict]:
    """Return positional labels and eligibility; never emit patient records.

    Day 1 = first positive-use date. Days 331--360 = offsets 330--359.
    Calendar follow-up is measured against the extract-wide latest session,
    never a patient's last transmission. Unreported nights count as zero,
    matching the original KPSC analysis convention.
    """
    if cohort.MRN.duplicated().any():
        raise ValueError("Cohort contains duplicate patient keys")
    frame = cohort.reset_index(drop=True).copy()
    frame["position"] = np.arange(len(frame))
    with duckdb.connect() as con:
        con.execute("SET threads=8")
        con.execute("SET memory_limit='6GB'")
        con.from_parquet(str(nights_path)).create_view("source_nights")
        extract = pd.Timestamp(con.execute("SELECT MAX(sess) FROM source_nights").fetchone()[0])
        con.register("cohort", frame)
        con.execute("""
            CREATE TEMP TABLE nights AS
            SELECT n.mrn, CAST(n.sess AS DATE) AS sess, MAX(n.usage) AS usage
            FROM source_nights n JOIN cohort c ON n.mrn = c.MRN
            WHERE n.sess >= CAST(c.setup_dt AS DATE)
            GROUP BY n.mrn, CAST(n.sess AS DATE)
        """)
        out = con.execute("""
            WITH anchors AS (
                SELECT c.position, c.MRN, c.split,
                       CAST(c.setup_dt AS DATE) AS setup_dt,
                       CAST(c.first_used AS DATE) AS stored_first_used,
                       MIN(n.sess) FILTER (WHERE n.usage > 0) AS first_used
                FROM cohort c LEFT JOIN nights n ON c.MRN = n.mrn
                GROUP BY ALL
            )
            SELECT a.position, a.split, a.setup_dt, a.first_used,
                   a.stored_first_used,
                   COALESCE(SUM(CASE WHEN n.usage > 0 THEN n.usage ELSE 0 END), 0)
                       AS month12_minutes
            FROM anchors a LEFT JOIN nights n ON n.mrn = a.MRN
                AND n.sess BETWEEN a.first_used + INTERVAL 330 DAY
                               AND a.first_used + INTERVAL 359 DAY
            GROUP BY ALL ORDER BY a.position
        """).df()
    if len(out) != len(frame) or out.first_used.isna().any():
        raise ValueError("Wide nightly cache does not cover every original first-use anchor")
    if not out.first_used.equals(out.stored_first_used):
        raise ValueError("Reconstructed first-use anchors differ from original row map")
    end = out.first_used + pd.Timedelta(days=359)
    # The source cache is bounded at setup+730; ensure it cannot truncate a target.
    if (end > out.setup_dt + pd.Timedelta(days=730)).any():
        raise ValueError("A requested outcome window extends beyond the nightly cache bound")
    out["eligible"] = end <= extract
    mean_hours = out.month12_minutes / 30 / 60
    for key, column in OUTCOMES:
        threshold = {"1yr_4h": 4, "1yr_2h": 2}.get(key)
        out[column] = (mean_hours >= threshold if threshold else out.month12_minutes > 0).astype("int8")
    stats = {
        "anchor": "first positive CPAP use on or after setup, counted as day 1",
        "outcome_days": [331, 360], "date_offsets_inclusive": [330, 359],
        "denominator_nights": 30, "extract_date": str(extract.date()),
        "missing_nights": "zero, following existing KPSC convention",
        "eligibility": "calendar follow-up through first_use + 359 days",
        "first_use_anchor_matches_original": True,
        "splits": {},
    }
    for split in ("main", "temp"):
        rows = out.loc[out.split.eq(split)]
        eligible = rows.loc[rows.eligible]
        stats["splits"][split] = {
            "original_n": len(rows), "eligible_n": len(eligible),
            "excluded_incomplete_followup": int((~rows.eligible).sum()),
            "positive_n": {key: int(eligible[col].sum()) for key, col in OUTCOMES},
        }
    return out[["position", "split", "eligible", *[col for _, col in OUTCOMES]]], stats


def source_folder(tag: str) -> Path:
    return (EARLY_ROOT if tag in {"use7", "use14", "use30", "use7_full"} else DAILY_ROOT) / tag


def prepare() -> dict:
    """Build new labels and copy only the existing safe predictor columns locally."""
    if (LOCAL_ROOT / "prepared.json").exists():
        raise FileExistsError("Prepared exploratory inputs already exist; use --resume")
    cohort = pd.read_csv(ROW_MAP, usecols=["MRN", "split", "setup_dt", "first_used"],
                         parse_dates=["setup_dt", "first_used"])
    daily_map = pd.read_csv(DAILY_ROOT / "_cohort_row_map.csv",
                            usecols=["MRN", "split", "setup_dt", "first_used"],
                            parse_dates=["setup_dt", "first_used"])
    if not cohort.equals(daily_map[cohort.columns]):
        raise ValueError("Daily and early-CPAP source row maps differ")
    labels, stats = build_labels(cohort, NIGHTS)
    LOCAL_ROOT.mkdir(parents=True, exist_ok=True)
    for tag in CONFIGS:
        destination = LOCAL_ROOT / tag
        destination.mkdir(exist_ok=True)
        for split, suffix in (("main", ""), ("temp", "_temp")):
            selected = labels.loc[labels.split.eq(split)].reset_index(drop=True)
            source = pq.ParquetFile(source_folder(tag) / f"X_{tag}{suffix}.parquet")
            if source.metadata.num_rows != len(selected):
                raise ValueError(f"{tag}/{split}: source feature count differs from row map")
            metadata = source.schema_arrow.pandas_metadata or {}
            indices = {col for col in metadata.get("index_columns", []) if isinstance(col, str)}
            excluded = {*ro.DROP_COLS, "p95_available", *indices}
            columns = [col for col in source.schema_arrow.names if col not in excluded]
            if {"MRN", "mrn", "first_used", "setup_dt"}.intersection(columns):
                raise ValueError("Identifier/date metadata appeared among predictor columns")
            features = source.read(columns=columns).to_pandas(ignore_metadata=True)
            mask = selected.eligible.to_numpy()
            features.loc[mask].reset_index(drop=True).to_parquet(
                destination / f"X_{tag}{suffix}.parquet", index=False)
            for key, column in OUTCOMES:
                selected.loc[mask, [column]].reset_index(drop=True).to_parquet(
                    destination / f"y_{tag}_{key}{suffix}.parquet", index=False)
    stats["configurations"] = CONFIGS
    stats["model_count"] = len(CONFIGS) * len(OUTCOMES)
    stats["source_code_sha256"] = {
        name: hashlib.sha256((Path(__file__).parent / name).read_bytes()).hexdigest()
        for name in (Path(__file__).name, "xgboost_pipeline.py", "train_early_cpap.py")
    }
    (LOCAL_ROOT / "prepared.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    RESULT_ROOT.mkdir(parents=True, exist_ok=True)
    (RESULT_ROOT / "outcome_definition.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats


def configure(smoke: bool = False, worker: int | None = None) -> None:
    """Reuse the current main-analysis encoder and unchanged nested-CV engine."""
    root = RESULT_ROOT / "smoke" if smoke else RESULT_ROOT
    if worker is not None:
        root = root / "workers" / f"worker{worker}"
    ro.DATA_ROOT = LOCAL_ROOT
    ro.MODELS_DIR = ro.PROJ_ROOT / "models" / "exploratory" / RUN_ID
    if smoke:
        ro.MODELS_DIR = ro.MODELS_DIR / "smoke"
    ro.PERF_DIR = root / "performance"
    ro.PROBA_DIR = LOCAL_ROOT / ("smoke_predictions" if smoke else "predictions")
    ro.SUMMARY_NAME = "auroc_summary.csv"
    ro.ART_PREFIX = "fu331_360_"
    ro.FAMILIES = {tag: tag for tag in CONFIGS}
    ro.X_TEMPLATE, ro.Y_TEMPLATE = "X_{tag}{suffix}.parquet", "y_{tag}_{okey}{suffix}.parquet"
    ro.OUTCOMES = OUTCOMES
    ro.MODELS = [(f"{tag}_{key}", tag, key, col) for tag in CONFIGS for key, col in OUTCOMES]
    ro.load_and_encode = early.load_and_encode
    ro.shap_report = lambda *_args: None  # AUROC-only exploratory request; no SHAP work.
    if smoke:
        ro.N_OUTER, ro.N_INNER, ro.N_TRIALS, ro.N_BOOT = 2, 2, 4, 200
    for directory in (ro.MODELS_DIR, ro.PERF_DIR, ro.PROBA_DIR):
        directory.mkdir(parents=True, exist_ok=True)


def write_progress(path: Path, progress: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(progress, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--models", nargs="+")
    parser.add_argument("--worker", type=int, choices=range(4))
    args = parser.parse_args()
    if not args.resume:
        stats = prepare()
    else:
        stats = json.loads((LOCAL_ROOT / "prepared.json").read_text())
    print(json.dumps(stats, indent=2), flush=True)
    if args.prepare_only:
        return
    configure(args.smoke, args.worker)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.FileHandler(ro.PERF_DIR / "training.log", encoding="utf-8"),
                                  logging.StreamHandler()])
    selected = ro.MODELS
    if args.models:
        if set(args.models) - {model[0] for model in selected}:
            raise ValueError("Unknown exploratory model selection")
        selected = [model for model in selected if model[0] in args.models]
    elif args.smoke:
        selected = [model for model in selected if model[0] == "use1_1yr_4h"]
    path = ro.PERF_DIR / "progress.json"
    progress = json.loads(path.read_text()) if args.resume and path.exists() else {
        "started_utc": datetime.now(timezone.utc).isoformat(), "models": {},
        "expected_models": [model[0] for model in selected], "smoke": args.smoke,
        "shap": "not requested", "outcome_definition": stats,
        "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    cache = {}
    started = time.time()
    for name, tag, key, column in selected:
        if progress["models"].get(name, {}).get("status") == "ok":
            continue
        if (ro.MODELS_DIR / f"{ro.art(name)}.joblib").exists():
            raise FileExistsError(f"Incomplete artifacts for {name}; investigate before overwriting")
        progress["models"][name] = {"status": "running"}
        write_progress(path, progress)
        if tag not in cache:
            cache[tag] = ro.load_and_encode(tag)
        try:
            result = ro.run_one_model(name, tag, key, column, *cache[tag])
            result.pop("shap_ok", None)
            result["shap"] = "not requested"
            progress["models"][name] = result
        except Exception as exc:
            progress["models"][name] = {"status": "error", "error_type": type(exc).__name__}
            write_progress(path, progress)
            raise
        write_progress(path, progress)
    progress["finished_utc"] = datetime.now(timezone.utc).isoformat()
    progress["elapsed_minutes_this_invocation"] = round((time.time() - started) / 60, 1)
    write_progress(path, progress)


if __name__ == "__main__":
    main()
