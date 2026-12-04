"""Dump held-out-test predicted probabilities for the 12 final_v4 logistic-regression models.

`train_logistic_comparator.py` computes `te_pred` but only ever saves the AUC, so there is nothing on
disk to draw a decision curve from. Rather than re-run that whole pipeline (~35 min, and it
would rewrite every OR table and forest plot), this script imports it as a module and
replays ONLY the split -> prepare_features -> fit_logit -> predict path, reusing its exact
functions so the modelling logic cannot drift.

Self-check: the test AUC recomputed here must reproduce performance_summary_logreg_v4.csv
to 4 dp for all 12 models, otherwise the replay diverged and the script aborts.

Outputs: results/logistic-regression/predicted_proba/v4_{family}_{outcome}_test_proba.csv
         with columns row_id,y_true,y_pred_proba -- row_id is the positional index into
         X_{tag}_ins.parquet, the same convention the XGBoost proba files use.

Run: conda run -n myenv2 python -m phase2_adherence_prediction.export_logistic_predictions
"""

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

import phase2_adherence_prediction.train_logistic_comparator as lr

OUT_DIR = lr.OUT / "predicted_proba"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    perf = (
        pd.read_csv(lr.OUT / "performance_summary_logreg_v4.csv")
        .query("eval_set == 'test'")
        .set_index("model")["auc"]
    )

    bad: list[str] = []
    for fam, folder_name in lr.FAMILIES.items():
        folder = lr.IMP_ROOT / folder_name
        X = pd.read_parquet(folder / f"X_{fam}_ins.parquet").reset_index(drop=True)
        for okey, _ycol in lr.OUTCOMES:
            name = f"v4_{fam}_{okey}"
            y = (pd.read_parquet(folder / f"y_{fam}_ins_{okey}.parquet")
                 .iloc[:, 0].to_numpy().astype(int))

            # Identical to run_logreg_v4.run_model lines 316-334.
            tr_idx, te_idx = train_test_split(
                np.arange(len(X)), test_size=lr.TEST_SIZE, stratify=y, random_state=lr.SEED)
            prep = lr.prepare_features(X, tr_idx)
            Xtr = prep["scale"](X.iloc[tr_idx])[prep["cols"]]
            res, used = lr.fit_logit(Xtr, y[tr_idx])
            Xte = prep["scale"](X.iloc[te_idx])[used]
            te_pred = res.predict(sm.add_constant(Xte, has_constant="add")).to_numpy(dtype=float)

            auc = roc_auc_score(y[te_idx], te_pred)
            ref = float(perf.loc[name])
            ok = round(auc, 4) == round(ref, 4)
            bad += [] if ok else [f"{name}: replay AUC {auc:.4f} != summary {ref:.4f}"]

            pd.DataFrame({"row_id": te_idx, "y_true": y[te_idx], "y_pred_proba": te_pred}) \
                .to_csv(OUT_DIR / f"{name}_test_proba.csv", index=False)
            print(f"{name:<26} n={len(te_idx):>6}  n_feat={len(used):>3}  "
                  f"AUC={auc:.4f} (summary {ref:.4f}) {'OK' if ok else 'MISMATCH'}")

    if bad:
        raise SystemExit("Replay diverged from the recorded run:\n  " + "\n  ".join(bad))
    print(f"\n12/12 reproduce the recorded test AUC -> {OUT_DIR}")


if __name__ == "__main__":
    main()
