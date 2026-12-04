"""Multivariable logistic-regression + odds-ratio analysis on the final_v4 cohort.

Reads the KNN-imputed, model-ready sets built by ``impute_predictors.py`` from
``data/final_v4_imputed`` and fits 12 models = 3 cohort families
x {cms, 1yr_any, 1yr_2h, 1yr_4h}, mirroring the XGBoost pipeline's split so the
two are directly comparable.

Per model (statsmodels Logit for real ORs with 95% CIs and p-values):
  1. Drop a reference dummy per one-hot group (RACE_ETH/SMOKING_STATUS/BEDTIME/
     WAKETIME) so the design is identifiable with an intercept; ORs read vs the
     reference level.
  2. Drop zero-variance and near-constant binary flags (minority < 1%) that cause
     quasi-separation.
  3. Standardize continuous predictors (fit on train) -> comparable OR-per-1-SD;
     binary predictors keep their natural OR (level vs reference).
  4. VIF-prune collinear predictors (drop max VIF while > 10) -- resolves
     Charlson/Elixhauser aggregate-vs-component, BMI/WT/HT, AHI/supine variants,
     ODI4PCT variants, EDUCATION3/6, etc.
  5. Stratified 80/20 split (seed 42, per-outcome), fit Logit on train (drop-and-
     refit if separation leaves any infinite SE), FDR-adjust p across features.
  6. Discrimination: AUC + stratified-bootstrap 95% CI on 5-fold OOF (train),
     held-out test, and the external temporal holdout.

Deliverables under ``results/logistic-regression/``:
  or_tables/v4_{fam}_{okey}_or.csv        per-model OR table (OR, CI, p, FDR-q)
  forest/v4_{fam}_{okey}_forest.png       top-20 forest plot
  params/v4_{fam}_{okey}_params.json      features used + all drops + config
  performance_summary_logreg_v4.csv       AUC (oof/test/temporal) for all 12
  all_or_long.csv                         every feature x every model (tidy)
  top_factors_summary.csv                 factors ranked by cross-model association

Run under conda env ``myenv2``:
    python -m phase2_adherence_prediction.train_logistic_comparator
"""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.linalg import qr
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from statsmodels.stats.multitest import multipletests

# ---------------------------------------------------------------------------
IMP_ROOT = Path(__file__).resolve().parents[1] / Path("data/final_v4_imputed")
PROJ = Path(__file__).resolve().parents[1]
OUT = PROJ / "results" / "logistic-regression"

FAMILIES = {"74k": "ins_74k", "15k": "ins_15k", "15k_noquest": "ins_15k_noquest"}
OUTCOMES = [
    ("cms", "adherence_flag"),
    ("1yr_any", "out_anyuse_d330_360"),
    ("1yr_2h", "out_ge2h_d330_360_mean"),
    ("1yr_4h", "out_ge4h_d330_360_mean"),
]

SEED, TEST_SIZE, N_BOOT = 42, 0.2, 2000
VIF_THRESH = 10.0
RARE_BIN_MIN = 0.01  # drop binary flags with < 1% minority (separation guard)

# one-hot groups -> preferred reference level (else first non-Unknown level)
ONEHOT_PREFIXES = {
    "RACE_ETH_": "RACE_ETH_White",
    "SMOKING_STATUS_": "SMOKING_STATUS_Never",
    "BEDTIME_": None,
    "WAKETIME_": None,
}

log = logging.getLogger("logreg")


# ===========================================================================
# Feature preparation
# ===========================================================================
def is_binary(s: pd.Series) -> bool:
    """True if every value is (within float tolerance of) 0 or 1 -- tolerant so a
    clean 0/1 flag isn't misread as continuous after any float round-trip."""
    u = np.unique(s.dropna().to_numpy(dtype="float64"))
    return bool(u.size) and bool(np.all(np.isclose(u, 0.0) | np.isclose(u, 1.0)))


def drop_reference_dummies(cols: list[str]) -> tuple[list[str], dict[str, str]]:
    """Drop one reference column per one-hot group so the design is identifiable
    with an intercept. Never use an 'Unknown' level as the reference."""
    keep, refs = list(cols), {}
    for prefix, preferred in ONEHOT_PREFIXES.items():
        group = [c for c in keep if c.startswith(prefix)]
        if len(group) < 2:
            continue
        ref = preferred if preferred in group else next(
            (c for c in sorted(group) if not c.endswith("Unknown")), sorted(group)[0]
        )
        keep.remove(ref)
        refs[prefix.rstrip("_")] = ref
    return keep, refs


def vif_prune(Xtr: pd.DataFrame, thresh: float = VIF_THRESH) -> tuple[list[str], list[dict]]:
    """Greedy VIF pruning. VIF_i = (R^-1)_ii on the predictor correlation matrix
    (exact for standardized predictors); drop the max while > thresh. pinv +
    most-collinear fallback keeps it robust to any residual exact collinearity."""
    cols = list(Xtr.columns)
    dropped: list[dict] = []
    while len(cols) > 1:
        A = Xtr[cols].to_numpy(dtype="float64")
        R = np.corrcoef(A, rowvar=False)
        R = np.nan_to_num(R, nan=0.0)
        try:
            vif = np.diag(np.linalg.inv(R))
        except np.linalg.LinAlgError:
            off = np.sum(np.abs(R), axis=1) - 1.0
            j = int(np.argmax(off))
            dropped.append({"feature": cols[j], "vif": float("inf")})
            cols.pop(j)
            continue
        jmax = int(np.argmax(vif))
        if vif[jmax] > thresh:
            dropped.append({"feature": cols[jmax], "vif": round(float(vif[jmax]), 2)})
            cols.pop(jmax)
            continue
        break
    return cols, dropped


def full_rank_prune(Xtr_std: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Drop columns that are (near-)exactly linearly dependent given an intercept,
    via pivoted QR on [1, X]. Catches dependencies VIF misses -- VIF excludes the
    intercept, so a predictor equal to (const - other dummies) has finite VIF yet
    makes the information matrix singular (Hessian inversion fails)."""
    cols = list(Xtr_std.columns)
    A = np.column_stack([np.ones(len(Xtr_std)), Xtr_std.to_numpy(dtype="float64")])
    names = ["__const__"] + cols
    _, R, piv = qr(A, mode="economic", pivoting=True)
    diag = np.abs(np.diag(R))
    tol = diag[0] * 1e-9 if diag.size else 0.0
    dependent = [names[piv[i]] for i in range(len(diag))
                 if diag[i] < tol and names[piv[i]] != "__const__"]
    return [c for c in cols if c not in dependent], dependent


def prepare_features(X: pd.DataFrame, tr_idx) -> dict:
    """Reference-drop -> near-constant drop -> standardize continuous (fit on train)
    -> VIF-prune. All fit-time decisions use TRAIN rows only."""
    cols, refs = drop_reference_dummies(list(X.columns))
    Xtr_raw = X.iloc[tr_idx][cols]

    # near-constant binary flags (separation guard) -- decided on train
    binary = [c for c in cols if is_binary(X[c])]
    cont = [c for c in cols if c not in binary]
    rare = [c for c in binary if min(Xtr_raw[c].mean(), 1 - Xtr_raw[c].mean()) < RARE_BIN_MIN]
    zerovar = [c for c in cols if Xtr_raw[c].nunique() <= 1]
    drop_const = sorted(set(rare) | set(zerovar))
    cols = [c for c in cols if c not in drop_const]
    binary = [c for c in binary if c not in drop_const]
    cont = [c for c in cont if c not in drop_const]

    # standardize continuous on train
    mu = X.iloc[tr_idx][cont].mean()
    sd = X.iloc[tr_idx][cont].std(ddof=0).replace(0.0, 1.0)

    def scale(df: pd.DataFrame) -> pd.DataFrame:
        out = df[cols].copy()
        out[cont] = (out[cont] - mu) / sd
        return out

    Xtr_s = scale(X.iloc[tr_idx])
    keep, vif_dropped = vif_prune(Xtr_s)
    keep, rank_dropped = full_rank_prune(Xtr_s[keep])  # remove residual exact deps
    cont_keep = [c for c in cont if c in keep]

    return {
        "cols": keep, "cont": cont_keep, "binary": [c for c in binary if c in keep],
        "refs": refs, "drop_const": drop_const, "vif_dropped": vif_dropped,
        "rank_dropped": rank_dropped,
        "mu": mu[cont_keep], "sd": sd[cont_keep],
        "scale": lambda df: (
            df[keep].assign(**{c: (df[c] - mu[c]) / sd[c] for c in cont_keep})
        ),
    }


# ===========================================================================
# Fitting + metrics
# ===========================================================================
def fit_logit(Xd: pd.DataFrame, y: np.ndarray):
    """Fit logistic regression via GLM Binomial (IRLS) -- numerically robust and
    yields valid SEs on a full-rank design. As a safety net, if separation leaves a
    few features with non-finite SEs, drop just those and refit; abort loudly rather
    than silently returning an empty model. Returns (result, features_used)."""
    cols = list(Xd.columns)
    res = None
    for _ in range(4):
        Xc = sm.add_constant(Xd[cols], has_constant="add")
        res = sm.GLM(y, Xc, family=sm.families.Binomial()).fit()
        bad = [c for c in cols if not np.isfinite(res.bse.get(c, np.nan))]
        if not bad:
            return res, cols
        if len(bad) > max(1, len(cols) // 2):
            raise RuntimeError(f"GLM produced non-finite SEs for {len(bad)}/{len(cols)} "
                               f"features -- design still ill-conditioned: {bad[:10]}")
        log.warning("    separation: dropping %d unstable feature(s): %s", len(bad), bad)
        cols = [c for c in cols if c not in bad]
    return res, cols


def bootstrap_auc_ci(y_true, y_score, seed=SEED, alpha=0.05):
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score, dtype=float)
    auc = float(roc_auc_score(y_true, y_score))
    rng = np.random.default_rng(seed)
    pos, neg = np.where(y_true == 1)[0], np.where(y_true == 0)[0]
    boots = np.empty(N_BOOT)
    for b in range(N_BOOT):
        idx = np.concatenate([rng.choice(pos, len(pos), True), rng.choice(neg, len(neg), True)])
        boots[b] = roc_auc_score(y_true[idx], y_score[idx])
    lo, hi = np.percentile(boots, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return auc, float(lo), float(hi)


def oof_auc(Xd: pd.DataFrame, y: np.ndarray):
    """5-fold stratified OOF AUC on the training design (features already fixed)."""
    oof = np.zeros(len(y))
    skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
    for tr, va in skf.split(Xd, y):
        res = sm.GLM(y[tr], sm.add_constant(Xd.iloc[tr], has_constant="add"),
                     family=sm.families.Binomial()).fit()
        oof[va] = res.predict(sm.add_constant(Xd.iloc[va], has_constant="add"))
    return bootstrap_auc_ci(y, oof)


# ===========================================================================
# Per-model driver
# ===========================================================================
def or_table(res: sm.Logit, used: list[str], cont: set[str], refs: dict, name: str) -> pd.DataFrame:
    params, bse, pvals = res.params, res.bse, res.pvalues
    ci = res.conf_int()
    rows = []
    for c in ["const"] + used:
        coef = float(params[c])
        rows.append({
            "feature": c,
            "scale": ("intercept" if c == "const"
                      else "per_1SD" if c in cont else "per_unit_vs_ref"),
            "coef": coef, "std_err": float(bse[c]),
            "OR": float(np.exp(coef)),
            "OR_ci_low": float(np.exp(ci.loc[c, 0])),
            "OR_ci_high": float(np.exp(ci.loc[c, 1])),
            "p_value": float(pvals[c]),
        })
    tbl = pd.DataFrame(rows)
    feat = tbl["feature"] != "const"
    q = np.full(len(tbl), np.nan)
    if feat.any():
        q[feat.values] = multipletests(tbl.loc[feat, "p_value"], method="fdr_bh")[1]
    tbl["p_fdr_bh"] = q
    tbl["direction"] = np.where(tbl["OR"] > 1, "higher-adherence", "lower-adherence")
    tbl.loc[tbl["feature"] == "const", "direction"] = ""
    tbl["reference_levels"] = json.dumps(refs)
    tbl["model"] = name
    return tbl.sort_values("p_value").reset_index(drop=True)


def forest_plot(tbl: pd.DataFrame, name: str, path: Path, top: int = 20) -> None:
    d = tbl[tbl["feature"] != "const"].copy()
    d = d.reindex(d["coef"].abs().sort_values(ascending=False).index).head(top)
    d = d.iloc[::-1]
    y = np.arange(len(d))
    sig = d["p_fdr_bh"] < 0.05
    colors = np.where(d["OR"] > 1, "#2c7fb8", "#d95f0e")
    plt.figure(figsize=(9, max(4, 0.42 * len(d))))
    plt.hlines(y, d["OR_ci_low"], d["OR_ci_high"], color=colors, alpha=0.6, lw=2)
    plt.scatter(d["OR"], y, s=[46 if s else 22 for s in sig],
                c=colors, edgecolor="k", linewidth=[0.8 if s else 0 for s in sig], zorder=3)
    plt.axvline(1.0, color="k", ls="--", lw=1, alpha=0.6)
    plt.xscale("log")
    plt.yticks(y, d["feature"])
    plt.xlabel("Odds ratio (log scale; filled+outlined = FDR q<0.05)")
    plt.title(f"{name} — top {len(d)} |effect| (blue=higher, orange=lower adherence)")
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close("all")


def write_perf(rows: list[dict]) -> None:
    path = OUT / "performance_summary_logreg_v4.csv"
    new = pd.DataFrame(rows)
    if path.exists():
        old = pd.read_csv(path)
        keys = set(zip(new["model"], new["eval_set"]))
        mask = [(m, e) not in keys for m, e in zip(old["model"], old["eval_set"])]
        new = pd.concat([old[mask], new], ignore_index=True)
    new.to_csv(path, index=False)


def run_model(fam: str, folder: Path, okey: str, ycol: str) -> pd.DataFrame:
    name = f"v4_{fam}_{okey}"
    t0 = time.time()
    log.info("=" * 68)
    log.info("MODEL %s (cohort=%s outcome=%s)", name, fam, okey)

    X = pd.read_parquet(folder / f"X_{fam}_ins.parquet").reset_index(drop=True)
    X_temp = pd.read_parquet(folder / f"X_{fam}_ins_temp.parquet").reset_index(drop=True)
    y = pd.read_parquet(folder / f"y_{fam}_ins_{okey}.parquet").iloc[:, 0].to_numpy().astype(int)
    y_temp = pd.read_parquet(folder / f"y_{fam}_ins_{okey}_temp.parquet").iloc[:, 0].to_numpy().astype(int)

    tr_idx, te_idx = train_test_split(
        np.arange(len(X)), test_size=TEST_SIZE, stratify=y, random_state=SEED)
    prep = prepare_features(X, tr_idx)
    used0 = prep["cols"]
    Xtr = prep["scale"](X.iloc[tr_idx])[used0]
    ytr = y[tr_idx]
    log.info("    n_train=%d n_test=%d n_temp=%d | features: %d kept "
             "(%d const/rare + %d VIF dropped)", len(tr_idx), len(te_idx), len(X_temp),
             len(used0), len(prep["drop_const"]), len(prep["vif_dropped"]))

    res, used = fit_logit(Xtr, ytr)
    cont_used = set(prep["cont"]) & set(used)

    # ---- discrimination: oof (train) + test + temporal ----
    Xte = prep["scale"](X.iloc[te_idx])[used]
    Xtp = prep["scale"](X_temp)[used]
    oof = oof_auc(Xtr[used], ytr)
    te_pred = res.predict(sm.add_constant(Xte, has_constant="add"))
    tp_pred = res.predict(sm.add_constant(Xtp, has_constant="add"))
    te_auc = bootstrap_auc_ci(y[te_idx], te_pred)
    tp_auc = bootstrap_auc_ci(y_temp, tp_pred)
    log.info("    AUC  oof=%.4f [%.4f,%.4f]  test=%.4f [%.4f,%.4f]  temporal=%.4f [%.4f,%.4f]",
             *oof, *te_auc, *tp_auc)

    # ---- OR table + forest ----
    tbl = or_table(res, used, cont_used, prep["refs"], name)
    tbl.insert(1, "cohort", fam)
    tbl.insert(2, "outcome", okey)
    tbl.to_csv(OUT / "or_tables" / f"{name}_or.csv", index=False)
    forest_plot(tbl, name, OUT / "forest" / f"{name}_forest.png")

    (OUT / "params" / f"{name}_params.json").write_text(json.dumps({
        "model": name, "cohort": fam, "outcome_key": okey, "y_column": ycol,
        "n_train": len(tr_idx), "n_test": len(te_idx), "n_temporal": len(X_temp),
        "n_features_used": len(used), "features_used": used,
        "reference_levels": prep["refs"],
        "dropped_zero_or_rare": prep["drop_const"],
        "dropped_vif": prep["vif_dropped"],
        "dropped_rank_deficient": prep["rank_dropped"],
        "auc": {"oof": oof[0], "test": te_auc[0], "temporal": tp_auc[0]},
        "config": {"seed": SEED, "test_size": TEST_SIZE, "n_boot": N_BOOT,
                   "vif_thresh": VIF_THRESH, "rare_bin_min": RARE_BIN_MIN},
    }, indent=2, default=str))

    common = {"model": name, "cohort": fam, "outcome": okey,
              "n_features": len(used), "ci_method": "bootstrap_percentile", "n_boot": N_BOOT}
    write_perf([
        {**common, "eval_set": "oof_cv", "n": len(ytr), "n_pos": int(ytr.sum()),
         "prevalence": round(float(ytr.mean()), 4),
         "auc": round(oof[0], 4), "ci_low": round(oof[1], 4), "ci_high": round(oof[2], 4)},
        {**common, "eval_set": "test", "n": len(te_idx), "n_pos": int(y[te_idx].sum()),
         "prevalence": round(float(y[te_idx].mean()), 4),
         "auc": round(te_auc[0], 4), "ci_low": round(te_auc[1], 4), "ci_high": round(te_auc[2], 4)},
        {**common, "eval_set": "temporal", "n": len(y_temp), "n_pos": int(y_temp.sum()),
         "prevalence": round(float(y_temp.mean()), 4),
         "auc": round(tp_auc[0], 4), "ci_low": round(tp_auc[1], 4), "ci_high": round(tp_auc[2], 4)},
    ])
    log.info("    DONE %s in %.1fs", name, time.time() - t0)
    return tbl


# ===========================================================================
def build_summaries(all_tbls: list[pd.DataFrame]) -> None:
    """Cross-model synthesis: tidy long table + a ranked 'most-associated' summary."""
    long = pd.concat(all_tbls, ignore_index=True)
    long = long[long["feature"] != "const"].copy()  # cohort/outcome set per-model
    long.to_csv(OUT / "all_or_long.csv", index=False)

    long["sig"] = long["p_fdr_bh"] < 0.05
    long["abs_coef"] = long["coef"].abs()
    g = long.groupby("feature").agg(
        n_models=("model", "nunique"),
        n_sig=("sig", "sum"),
        mean_OR=("OR", "mean"),
        median_OR=("OR", "median"),
        mean_abs_coef=("abs_coef", "mean"),
        n_higher=("direction", lambda s: (s == "higher-adherence").sum()),
        n_lower=("direction", lambda s: (s == "lower-adherence").sum()),
    ).reset_index()
    g["consistent_dir"] = np.where(
        g[["n_higher", "n_lower"]].min(axis=1) == 0, "consistent", "mixed")
    g = g.sort_values(["n_sig", "mean_abs_coef"], ascending=False).reset_index(drop=True)
    g.insert(0, "rank", np.arange(1, len(g) + 1))
    g.to_csv(OUT / "top_factors_summary.csv", index=False)
    log.info("Summaries written: all_or_long.csv, top_factors_summary.csv "
             "(%d unique features)", len(g))


def main() -> None:
    for sub in ("or_tables", "forest", "params"):
        (OUT / sub).mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(),
                                  logging.FileHandler(OUT / "run_logreg_v4.log", encoding="utf-8")])
    all_tbls: list[pd.DataFrame] = []
    for fam, folder_name in FAMILIES.items():
        folder = IMP_ROOT / folder_name
        for okey, ycol in OUTCOMES:
            all_tbls.append(run_model(fam, folder, okey, ycol))
    build_summaries(all_tbls)
    log.info("ALL DONE -> %s", OUT)


if __name__ == "__main__":
    main()
