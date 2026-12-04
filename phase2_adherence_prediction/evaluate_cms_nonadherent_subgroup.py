"""Apply frozen 1yr_4h models to CMS-nonadherent original holdout patients.

Run: conda run -n myenv2 python -m phase2_adherence_prediction.evaluate_cms_nonadherent_subgroup
Only aggregate results are exported; patient-level arrays remain local.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from phase2_adherence_prediction.xgboost_pipeline import bootstrap_auc_ci, clean_numeric, encode_features


ROOT = Path(__file__).resolve().parents[1]
DATA = Path(__file__).resolve().parents[1] / Path("data")
OUT = ROOT / "results/cms_nonadherent_1yr_4h_20261202"
Y_COLUMN = "out_ge4h_d330_360_mean"
N_BOOT = 2000
SEED = 42
MODEL_SPECS = (
    ("ec_use7_1yr_4h", "models/cpap_usage/main_analysis",
     "results/tree-based/cpap_data/main-analysis", "final_v4_earlycpap/use7", "use7"),
    ("upenn_parsimonious_15k_use7_cpap_1yr_4h", "models/upenn_parsimonious/7day_cpap",
     "results/tree-based/upenn_parsimonious/7day_cpap", "final_v4_earlycpap/use7_full", "use7_full"),
    ("upenn_parsimonious_15k_1yr_4h", "models/upenn_parsimonious",
     "results/tree-based/upenn_parsimonious", "final_v4/ins_15k", "15k_ins"),
)


def read_projected(path: Path, columns: list[str]) -> pd.DataFrame:
    """Read only required fields, ignoring any stored patient index metadata."""
    normalized = path.resolve().as_posix().lower()
    if any(token in normalized for token in (
        "/data/raw/", "/phi/", "/patient_records/", "_identified", "/.ssh/", "/.aws/"
    )) or path.name.lower().startswith(".env") or path.suffix.lower() in {".pem", ".key"}:
        raise ValueError("Prohibited input path")
    return pq.ParquetFile(path).read(columns=columns).to_pandas(ignore_metadata=True)


def cms_test_indices(y: np.ndarray, cms: np.ndarray, seed: int, test_size: float) -> np.ndarray:
    """Reconstruct the outcome-stratified holdout BEFORE applying CMS restriction."""
    if len(y) != len(cms) or not np.isin(y, [0, 1]).all() or not np.isin(cms, [0, 1]).all():
        raise ValueError("Aligned, complete binary outcome and CMS labels are required")
    _, test = train_test_split(
        np.arange(len(y)), test_size=test_size, stratify=y, random_state=seed
    )
    return test[cms[test] == 0]


def encode_predictors(path: Path, features: list[str]) -> pd.DataFrame:
    """Use the frozen artifact's feature order and race levels, not current defaults."""
    raw_columns = list(dict.fromkeys(
        "RACE_ETH" if column.startswith("RACE_ETH_") else column for column in features
    ))
    frame = clean_numeric(read_projected(path, raw_columns), "cms_holdout", "")
    levels = [column.removeprefix("RACE_ETH_") for column in features if column.startswith("RACE_ETH_")]
    encoded = encode_features(frame, {"RACE_ETH": levels} if levels else {})
    if set(encoded.columns) != set(features):
        raise ValueError("Frozen predictor schema mismatch")
    return encoded[features]


def main() -> None:
    if OUT.exists():
        raise FileExistsError("Preserve existing results; choose a new dated suffix")
    rows = []
    provenance = []
    reference_y = reference_cms = reference_test = reference_selected = None
    for name, model_dir, result_dir, data_dir, tag in MODEL_SPECS:
        model_path = ROOT / model_dir / f"{name}.joblib"
        metadata_path = ROOT / result_dir / "performance" / f"{name}_params.json"
        prediction_path = ROOT / result_dir / "predicted_proba" / f"{name}_test_proba.csv"
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        assert metadata["outcome_key"] == "1yr_4h" and metadata["y_column"] == Y_COLUMN
        folder = DATA / data_dir
        y = read_projected(folder / f"y_{tag}_1yr_4h.parquet", [Y_COLUMN])[Y_COLUMN].to_numpy()
        cms = read_projected(folder / f"y_{tag}_cms.parquet", ["adherence_flag"])["adherence_flag"].to_numpy()
        seed, test_size = metadata["config"]["seed"], metadata["config"]["test_size"]
        selected = cms_test_indices(y, cms, seed, test_size)
        _, test = train_test_split(np.arange(len(y)), test_size=test_size, stratify=y, random_state=seed)
        assert len(y) == 14906 and len(test) == metadata["n_test"] == 2982
        if reference_y is None:
            reference_y, reference_cms, reference_test, reference_selected = y, cms, test, selected
        else:
            assert np.array_equal(y, reference_y) and np.array_equal(cms, reference_cms)
            assert np.array_equal(test, reference_test) and np.array_equal(selected, reference_selected)

        # These CSVs contain only positional indices, binary labels, and scores.
        cached = pd.read_csv(prediction_path, usecols=["row_id", "y_true", "y_pred_proba"])
        assert np.array_equal(cached.row_id.to_numpy(), test), "Original holdout membership/order mismatch"
        assert np.array_equal(cached.y_true.to_numpy(), y[test]), "Original holdout labels mismatch"
        encoded = encode_predictors(folder / f"X_{tag}.parquet", metadata["features"])
        assert len(encoded) == len(y)
        model_hash = hashlib.sha256(model_path.read_bytes()).hexdigest()
        model = joblib.load(model_path)
        assert model.n_features_in_ == len(metadata["features"])
        assert np.array_equal(model.classes_, [0, 1])
        scores = model.predict_proba(encoded.iloc[test].to_numpy(dtype="float32"))[:, 1]
        assert np.isfinite(scores).all() and np.all((scores >= 0) & (scores <= 1))
        difference = float(np.max(np.abs(scores - cached.y_pred_proba.to_numpy())))
        assert difference < 1e-7, "Frozen-model predictions do not reproduce original scores"
        assert np.isclose(roc_auc_score(y[test], scores), metadata["test_auc"], atol=1e-10)
        restricted_y, restricted_scores = y[test][cms[test] == 0], scores[cms[test] == 0]
        assert np.array_equal(restricted_y, y[selected]) and set(restricted_y) == {0, 1}
        auc, low, high = bootstrap_auc_ci(restricted_y, restricted_scores, n_boot=N_BOOT, seed=SEED)
        assert hashlib.sha256(model_path.read_bytes()).hexdigest() == model_hash
        rows.append({
            "model": name + ".joblib", "outcome": "1yr_4h", "n_full_test": len(test),
            "n_cms_nonadherent": len(selected), "n_excluded_cms_adherent": len(test) - len(selected),
            "n_outcome_positive": int(restricted_y.sum()),
            "n_outcome_negative": int(len(restricted_y) - restricted_y.sum()),
            "outcome_prevalence": float(restricted_y.mean()), "auroc": auc,
            "ci_low": low, "ci_high": high, "ci_method": "stratified_bootstrap_percentile",
            "n_boot": N_BOOT, "bootstrap_seed": SEED,
        })
        provenance.append({
            "model_path": model_path.relative_to(ROOT).as_posix(), "model_sha256": model_hash,
            "metadata_path": metadata_path.relative_to(ROOT).as_posix(),
            "original_prediction_path": prediction_path.relative_to(ROOT).as_posix(),
            "data_directory": folder.as_posix(), "features": metadata["features"],
            "split_seed": seed, "test_size": test_size,
            "max_absolute_difference_from_original_predictions": difference,
        })
        print(f"Verified and evaluated {name}", flush=True)

    report = {
        "methods": {
            "cohort": "Original 20% held-out test split of the 14,906-person standard cohort, restricted afterward to adherence_flag == 0. Temporal validation excluded.",
            "cms_definition": "Stored CMS label: >=4 hours/night on >=70% of nights in the best 30-day window within days 1-90.",
            "outcome": "1yr_4h: stored out_ge4h_d330_360_mean, mean use >=4 hours/night during days 330-360; positive class = 1.",
            "models": "Apply the three existing frozen joblib artifacts without retraining. Use feature schemas stored alongside those artifacts.",
            "confidence_intervals": "95% percentile intervals from 2,000 within-class patient bootstrap resamples; seed 42; model held fixed.",
        },
        "validation": "Identical outcome/CMS vectors and selected holdout rows across all three models. Original holdout membership, labels, predictions and AUROCs reproduced. Model files unchanged. Only aggregate results exported.",
        "results": rows, "provenance": provenance,
    }
    OUT.mkdir(parents=True, exist_ok=False)
    pd.DataFrame(rows).to_csv(OUT / "auroc.csv", index=False)
    (OUT / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
