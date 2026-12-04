"""Incremental regression adjusted for age, sex, race/ethnicity and study year.

Reuses the original incremental fits, evaluation, bootstrap and output formats.
Only aggregate outputs are saved. Study dates are processed locally and never
printed or exported; direct identifier columns are not loaded.

Run: conda run -n myenv2 python -m phase1_baseline_associations.run_adjusted_associations --eval both
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
import phase1_baseline_associations.incremental_regression as I
from phase2_adherence_prediction.build_early_cpap_features import FULL17, QUEST_COLS, V4

P = I.P
OUT = ROOT / "results/logistic-regression/incremental_small"
ADJ = ["age", "GENDER", *P.RACE_KEEP, "study_year"]
ALIGN_COLS = ["age", "BMI", "AHI", "setup_latency", "ESS_comp"]


def build_slots() -> list[tuple[str, list[str]]]:
    """Keep existing hurdle pairs and evaluate smoking as one categorical term."""
    slots = []
    skip = {v[1] for v in I.PAIR_OF.values()} | set(P.SMOKE_KEEP[1:])
    for c in P.COLS:
        if c in ADJ or c in skip:
            continue
        if c in I.PAIR_OF:
            name, partner = I.PAIR_OF[c]
            slots.append((name, [c, partner]))
        elif c == P.SMOKE_KEEP[0]:
            slots.append(("SMOKING_STATUS", list(P.SMOKE_KEEP)))
        else:
            slots.append((c, [c]))
    return slots


SLOTS = build_slots()


def split_complete_cohort(source: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Reproduce the established temporal split and questionnaire-complete gate."""
    source = source.copy()
    dates = pd.to_datetime(source.pop("STUDY_DATE"), errors="coerce")
    if dates.isna().any():
        raise ValueError("Missing or invalid study dates; no dates were printed")
    cutoff = dates.max() - pd.DateOffset(months=6)
    source["study_year"] = dates.dt.year.astype(float)
    complete = source[QUEST_COLS].notna().all(axis=1)
    return tuple(source.loc[complete & mask].reset_index(drop=True)
                 for mask in (dates < cutoff, dates >= cutoff))


def verify_alignment(source: pd.DataFrame, stored: pd.DataFrame,
                     outcomes: dict[str, np.ndarray]) -> None:
    """Reject mismatched rows without including row values in exceptions."""
    if len(source) != len(stored):
        raise ValueError("Reconstructed and stored cohort lengths differ")
    for c in ALIGN_COLS:
        if not np.allclose(source[c].to_numpy(float), stored[c].to_numpy(float),
                           equal_nan=True):
            raise ValueError(f"Row alignment failed for predictor {c}")
    for key, column in P.OUTCOMES:
        if not np.array_equal(source[column].to_numpy(), outcomes[key]):
            raise ValueError(f"Row alignment failed for outcome {key}")


def load_designs() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    # Explicit usecols excludes MRNs, names, DOBs and all unrelated source fields.
    columns = sorted(set(["STUDY_DATE", *QUEST_COLS, *ALIGN_COLS,
                          *[c for _, c in P.OUTCOMES]]))
    source = pd.read_csv(FULL17, usecols=columns, low_memory=False)
    cohorts = split_complete_cohort(source)
    designs, targets = [], []
    for cohort, suffix in zip(cohorts, ("", "_temp")):
        y = {key: pd.read_parquet(P.IMP / f"y_15k_ins_{key}{suffix}.parquet")
             .iloc[:, 0].to_numpy().astype(int) for key, _ in P.OUTCOMES}
        original = pd.read_parquet(V4 / "ins_15k" / f"X_15k_ins{suffix}.parquet",
                                   columns=ALIGN_COLS).reset_index(drop=True)
        verify_alignment(cohort, original, y)
        imputed = pd.read_parquet(P.IMP / f"X_15k_ins{suffix}.parquet").reset_index(drop=True)
        for c in ALIGN_COLS:
            observed = original[c].notna().to_numpy()
            if len(imputed) != len(original) or not np.allclose(
                original.loc[observed, c].to_numpy(float),
                imputed.loc[observed, c].to_numpy(float)
            ):
                raise ValueError(f"Imputed row alignment failed for {c}")
        design = P.build_design(imputed)
        design["study_year"] = cohort["study_year"].to_numpy()
        if not np.isfinite(design.to_numpy(float)).all():
            raise ValueError("Nonfinite design values")
        designs.append(design)
        targets.append(y)
    return (*designs, {key: (targets[0][key], targets[1][key]) for key, _ in P.OUTCOMES})


def write_estimate_warnings(folder: Path) -> pd.DataFrame:
    """Flag sparse study-type estimates and unusable Wald intervals explicitly."""
    warnings = []
    paths = sorted(folder.glob("incremental_*_terms.csv"))
    paths += sorted(folder.glob("incremental_*_base_or.csv"))
    for path in paths:
        for row in pd.read_csv(path).itertuples():
            interval_ok = (np.isfinite([row.OR, row.OR_ci_low, row.OR_ci_high]).all()
                           and 0 < row.OR_ci_low <= row.OR <= row.OR_ci_high)
            sparse = row.feature == "HSAT_PSG"
            if sparse or not interval_ok or row.se_unstable:
                warnings.append({
                    "file": path.name, "outcome": row.outcome, "feature": row.feature,
                    "sparse_study_type": sparse, "wald_interval_usable": bool(interval_ok),
                    "se_unstable": bool(row.se_unstable),
                    "note": ("Only three minority-category observations in the full standard cohort. " if sparse else "")
                    + ("Wald interval is unbounded or numerically unusable; do not interpret the OR as a reliable association."
                       if not interval_ok else "Interpret the sparse estimate cautiously."),
                })
    result = pd.DataFrame(warnings, columns=["file", "outcome", "feature", "sparse_study_type",
                                           "wald_interval_usable", "se_unstable", "note"])
    result.to_csv(folder / "estimate_warnings.csv", index=False)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval", choices=["both", "temporal", "holdout"], default="both")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if any(OUT.iterdir()):
        raise FileExistsError("Output folder is not empty; preserve existing analysis outputs")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(),
                                  logging.FileHandler(OUT / "run.log", encoding="utf-8")])
    D, Dt, ydata = load_designs()
    cont = [c for c in D if not P.is_binary(D[c].to_numpy())]
    mu, sd = D[cont].mean(), D[cont].std(ddof=0).replace(0, 1)
    Dz, Dzt = D.copy(), Dt.copy()
    Dz[cont], Dzt[cont] = (D[cont] - mu) / sd, (Dt[cont] - mu) / sd
    modes = ["temporal", "holdout"] if args.eval == "both" else [args.eval]
    I.OUT, I.ADJ, I.SLOTS = OUT, ADJ, SLOTS
    P.DOMAIN["study_year"] = "ehr"
    manifest = {
        "analysis": "incremental_small", "created_date": "2026-10-10",
        "fixed_covariates": ADJ, "candidate_slots": dict(SLOTS),
        "moved_from_original_adjusters": [c for c in P.COLS if P.ROLE[c] == "adjust" and c not in ADJ],
        "n_standard": len(D), "n_temporal": len(Dt),
        "alignment_verified": "Five predictors and all four outcomes, row-for-row; observed imputed predictors also checked",
        "year_source": str(FULL17), "year_encoding": "Continuous calendar year, standardized per standard-cohort SD",
        "continuous_scaling": {c: {"mean": float(mu[c]), "sd": float(sd[c])} for c in cont},
        "race_reference": "White; Multiple/Native/Pacific collapsed into Other",
        "smoking_reference": "Never; Current/Former/Unknown enter together (3 df)",
        "modes": modes, "seed": I.SEED, "bootstrap_replicates": I.N_BOOT,
        "fdr": f"Benjamini-Hochberg across {len(SLOTS)} slots separately per outcome and evaluation mode",
        "caveats": [
            "Existing KNN imputation and scaling use the full standard cohort before internal splitting, matching the original analysis.",
            "HSAT_PSG minority category has only three standard-cohort observations; Wald ORs and CIs may be unreliable or unbounded.",
            "Associations adjust only for the fixed demographic/year covariates, not other candidate features.",
        ],
    }
    (OUT / "analysis_manifest_20261010.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    logging.info("Alignment verified; %d base terms, %d slots; n=%d temporal=%d",
                 len(ADJ), len(SLOTS), len(D), len(Dt))
    for mode in modes:
        I.run_mode(mode, Dz, Dzt, cont, ydata)
    write_estimate_warnings(OUT)
    logging.info("Complete: %s", OUT)


if __name__ == "__main__":
    main()
