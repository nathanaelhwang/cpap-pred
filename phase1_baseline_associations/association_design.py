"""Shared feature design and regression helpers for Phase 1.

The published demographic/year-adjusted analysis is run_adjusted_associations.py.
The standalone model retained here is the original helper implementation.
"""
from __future__ import annotations
import json, logging
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd
import statsmodels.api as sm
from scipy.linalg import qr
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from statsmodels.stats.multitest import multipletests

IMP = Path(__file__).resolve().parents[1] / Path("data/final_v4_imputed/ins_15k")
OUT = Path(__file__).resolve().parents[1] / "results/logistic-regression/parsimonious"
OUTCOMES = [("cms", "adherence_flag"), ("1yr_any", "out_anyuse_d330_360"),
            ("1yr_2h", "out_ge2h_d330_360_mean"), ("1yr_4h", "out_ge4h_d330_360_mean")]
SEED, N_BOOT = 42, 2000
log = logging.getLogger("parsimonious")

# (design column, role, domain) -- role drives FDR scope + reporting
RACE_KEEP = ["RACE_ETH_Asian", "RACE_ETH_Black", "RACE_ETH_Hispanic", "RACE_ETH_Other", "RACE_ETH_Unknown"]
SMOKE_KEEP = ["SMOKING_STATUS_Current", "SMOKING_STATUS_Former", "SMOKING_STATUS_Unknown"]
SPEC = (
    [("AHI", "exposure", "sleep"), ("log1p_T90", "exposure", "sleep"),
     ("HSAT_PSG", "adjust", "sleep"), ("setup_latency", "adjust", "sleep"),
     ("age", "adjust", "ehr"), ("GENDER", "adjust", "ehr")]
    + [(c, "adjust", "ehr") for c in RACE_KEEP]
    + [("education", "adjust", "ehr"), ("h_med_income_gp", "adjust", "ehr")]
    + [(c, "adjust", "ehr") for c in SMOKE_KEEP]
    + [("Charlson", "adjust", "ehr"),
       ("icdx_e_ex_Dep", "exposure", "ehr"), ("substance_use", "exposure", "ehr"),
       ("BMI", "exposure", "ehr"), ("insomnia_bin", "exposure", "ehr"),
       ("insomnia_days_supply", "exposure", "ehr"), ("no_show_pct", "exposure", "ehr"),
       ("flu", "exposure", "ehr"), ("med_bin", "exposure", "ehr"),
       ("med_adherence", "exposure", "ehr"),
       ("ESS_comp", "exposure", "quest"), ("ISI_comp", "exposure", "quest"),
       ("FOSQ_total", "exposure", "quest"), ("CLAUST", "exposure", "quest"),
       ("PARTNER", "exposure", "quest"), ("SHIFT", "exposure", "quest"),
       ("SLEEPTIME", "exposure", "quest"), ("RLS1", "exposure", "quest"),
       ("DROWSYDRIVING", "exposure", "quest"), ("STOP1", "exposure", "quest"),
       ("STOP3", "exposure", "quest"), ("CAFFEINE", "exposure", "quest")]
)
ROLE = {c: r for c, r, _ in SPEC}
DOMAIN = {c: d for c, _, d in SPEC}
COLS = [c for c, _, _ in SPEC]


def build_design(X: pd.DataFrame) -> pd.DataFrame:
    """Assemble the 32-term design (derived vars included) from an imputed 15k frame."""
    d = pd.DataFrame(index=X.index)
    # pass-through
    for c in ["AHI", "HSAT_PSG", "setup_latency", "age", "GENDER", "h_med_income_gp",
              "Charlson", "icdx_e_ex_Dep", "BMI", "insomnia_days_supply", "no_show_pct",
              "flu", "med_adherence", "ESS_comp", "ISI_comp", "FOSQ_total", "CLAUST",
              "PARTNER", "SHIFT", "SLEEPTIME", "RLS1", "DROWSYDRIVING", "STOP1", "STOP3",
              "CAFFEINE"]:
        d[c] = X[c].to_numpy()
    # derived
    d["log1p_T90"] = np.log1p(X["T90%"].to_numpy())
    d["substance_use"] = ((X["icdx_e_ex_Alcohol"] > 0.5) | (X["icdx_e_ex_DA"] > 0.5)
                          | (X["icdx_e_ex_Drug"] > 0.5)).astype(float).to_numpy()
    d["insomnia_bin"] = (1.0 - X["insomnia_days_supply_missing"].to_numpy())
    d["med_bin"] = (1.0 - X["med_adherence_missing"].to_numpy())
    d["education"] = X["EDUCATION3"].to_numpy()  # analyst choice: EDUCATION3, raw value
    # race: collapse rare into Other, keep White as reference (dropped)
    other = X["RACE_ETH_Other"].to_numpy()
    for r in ["RACE_ETH_Multiple", "RACE_ETH_Native Am Alaskan", "RACE_ETH_Pacific Islander"]:
        if r in X.columns:
            other = np.maximum(other, X[r].to_numpy())
    d["RACE_ETH_Other"] = other
    for r in ["RACE_ETH_Asian", "RACE_ETH_Black", "RACE_ETH_Hispanic", "RACE_ETH_Unknown"]:
        d[r] = X[r].to_numpy()
    for s in SMOKE_KEEP:
        d[s] = X[s].to_numpy()
    return d[COLS]


def is_binary(s: np.ndarray) -> bool:
    u = np.unique(s)
    return bool(np.all(np.isclose(u, 0.0) | np.isclose(u, 1.0)))


def bootstrap_auc_ci(y_true, y_score, seed=SEED):
    y_true = np.asarray(y_true).astype(int); y_score = np.asarray(y_score, float)
    auc = float(roc_auc_score(y_true, y_score)); rng = np.random.default_rng(seed)
    pos, neg = np.where(y_true == 1)[0], np.where(y_true == 0)[0]
    b = np.empty(N_BOOT)
    for i in range(N_BOOT):
        idx = np.concatenate([rng.choice(pos, len(pos), True), rng.choice(neg, len(neg), True)])
        b[i] = roc_auc_score(y_true[idx], y_score[idx])
    return auc, float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def fit_one(D: pd.DataFrame, Dt: pd.DataFrame, y: np.ndarray, yt: np.ndarray, okey: str) -> pd.DataFrame:
    cont = [c for c in D.columns if not is_binary(D[c].to_numpy())]
    mu = D[cont].mean()
    sd = D[cont].std(ddof=0).replace(0, 1)
    def z(df):
        o = df.copy(); o[cont] = (o[cont] - mu) / sd; return o
    Ds, Dts = z(D), z(Dt)

    # full-rank safety net (should be a no-op for the curated set); never drop silently
    A = np.column_stack([np.ones(len(Ds)), Ds.to_numpy(float)])
    _, R, piv = qr(A, mode="economic", pivoting=True)
    diag = np.abs(np.diag(R)); names = ["const"] + list(Ds.columns)
    dep = [names[piv[i]] for i in range(len(diag)) if diag[i] < diag[0] * 1e-9 and names[piv[i]] != "const"]
    if dep:
        log.warning("[%s] rank-deficient, dropping: %s", okey, dep)
    use = [c for c in Ds.columns if c not in dep]

    res = sm.GLM(y, sm.add_constant(Ds[use], has_constant="add"), family=sm.families.Binomial()).fit()
    ci = res.conf_int()
    rows = []
    for c in ["const"] + use:
        coef = float(res.params[c]); se = float(res.bse[c])
        rows.append({"feature": c, "role": ROLE.get(c, ""), "domain": DOMAIN.get(c, ""),
                     "scale": "intercept" if c == "const" else ("per_1SD" if c in cont else "per_unit_vs_ref"),
                     "coef": coef, "std_err": se, "OR": float(np.exp(coef)),
                     "OR_ci_low": float(np.exp(ci.loc[c, 0])), "OR_ci_high": float(np.exp(ci.loc[c, 1])),
                     "p_value": float(res.pvalues[c]),
                     "se_unstable": not np.isfinite(se)})
    tbl = pd.DataFrame(rows)
    # BH-FDR over the EXPOSURE terms only (the pre-specified hypotheses)
    exp_mask = tbl["role"] == "exposure"
    tbl["p_fdr_bh_exposures"] = np.nan
    if exp_mask.any():
        tbl.loc[exp_mask, "p_fdr_bh_exposures"] = multipletests(tbl.loc[exp_mask, "p_value"], method="fdr_bh")[1]
    tbl["direction"] = np.where(tbl["feature"] == "const", "",
                                np.where(tbl["OR"] > 1, "higher-adherence", "lower-adherence"))
    tbl["outcome"] = okey

    # discrimination: 5-fold CV (standard) + temporal
    oof = np.zeros(len(y)); skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
    for tr, va in skf.split(Ds[use], y):
        r = sm.GLM(y[tr], sm.add_constant(Ds[use].iloc[tr], has_constant="add"),
                   family=sm.families.Binomial()).fit()
        oof[va] = r.predict(sm.add_constant(Ds[use].iloc[va], has_constant="add"))
    cv = bootstrap_auc_ci(y, oof)
    tp = res.predict(sm.add_constant(Dts[use], has_constant="add"))
    temp = bootstrap_auc_ci(yt, tp)
    tbl.attrs["auc"] = {"cv": cv, "temporal": temp, "n": len(y), "n_temp": len(yt)}
    return tbl


# Forest row order: adjusters first, then EXPOSURES grouped by data domain.
BLOCKS = [
    ("Adjusted", [c for c in COLS if ROLE[c] == "adjust"]),
    ("Sleep study", [c for c in COLS if ROLE[c] == "exposure" and DOMAIN[c] == "sleep"]),
    ("EHR", [c for c in COLS if ROLE[c] == "exposure" and DOMAIN[c] == "ehr"]),
    ("Questionnaire", [c for c in COLS if ROLE[c] == "exposure" and DOMAIN[c] == "quest"]),
]
BLOCK_GAP = 1.7
# Kept in the model + OR tables, but hidden from the forests: near-constant flags
# (e.g. PSG ~1% of studies) whose enormous CIs otherwise dominate the x-axis.
PLOT_EXCLUDE = ("HSAT_PSG",)


def _layout(present: set) -> tuple[dict, list, float]:
    """feature -> row index (increasing downward), block spans, total height.
    A blank BLOCK_GAP separates blocks (room for a divider + section header)."""
    pos, spans, cur = {}, [], 0.0
    for bname, feats in BLOCKS:
        here = [f for f in feats if f in present]
        if not here:
            continue
        if pos:
            cur += BLOCK_GAP
        top = cur
        for f in here:
            pos[f] = cur
            cur += 1.0
        spans.append((bname, top, cur - 1.0))
    return pos, spans, cur - 1.0


def _draw(ax, tbl: pd.DataFrame, show_labels: bool, headers: bool, xlim=None) -> None:
    t = tbl[~tbl.feature.isin(("const", *PLOT_EXCLUDE))].set_index("feature")
    pos, spans, total = _layout(set(t.index))
    for f, row in pos.items():
        r = t.loc[f]
        color = "#2c7fb8" if r["OR"] > 1 else "#d95f0e"
        sig = (r["p_fdr_bh_exposures"] < 0.05) if r["role"] == "exposure" else (r["p_value"] < 0.05)
        ax.hlines(-row, r["OR_ci_low"], r["OR_ci_high"], color=color, alpha=.55, lw=1.7)
        ax.scatter(r["OR"], -row, s=46 if sig else 20, c=color, edgecolor="k",
                   linewidth=.8 if sig else 0, zorder=3)
    ax.axvline(1, color="k", ls="--", lw=1, alpha=.6)
    ax.set_xscale("log")
    ax.set_ylim(-total - 1, BLOCK_GAP + 1.2)
    for i, (bname, top, bot) in enumerate(spans):
        if i > 0:
            ax.axhline(-top + 0.9, color="grey", lw=0.6, alpha=0.45)
        if headers:
            ax.annotate(bname.upper(), xy=(0.01, -top + 1.15), xycoords=("axes fraction", "data"),
                        ha="left", va="center", fontsize=8.5, fontweight="bold", color="#555")
    ax.set_yticks([-p for p in pos.values()])
    ax.set_yticklabels(list(pos.keys()) if show_labels else [], fontsize=7.5)
    if xlim:
        ax.set_xlim(*xlim)


def forest(tbl: pd.DataFrame, okey: str, path: Path) -> None:
    # x-range from OR point estimates of the PLOTTED features only.
    ors = tbl.loc[~tbl.feature.isin(("const", *PLOT_EXCLUDE)), "OR"]
    xlim = (ors.min() * 0.82, ors.max() * 1.22)
    fig, ax = plt.subplots(figsize=(8.5, 11))
    _draw(ax, tbl, show_labels=True, headers=True, xlim=xlim)
    ax.set_xlabel("Adjusted OR (log scale; blue=higher / orange=lower adherence; filled=significant)")
    ax.set_title(f"Parsimonious model — {okey}: adjusted ORs\n(adjusters, then sleep / EHR / questionnaire exposures)")
    fig.tight_layout(); fig.savefig(path, dpi=150, bbox_inches="tight"); plt.close(fig)


def combined_forest(tbls: list[pd.DataFrame], path: Path) -> None:
    tmap = {t["outcome"].iloc[0]: t for t in tbls}
    order = [o for o, _ in OUTCOMES if o in tmap]
    allrows = pd.concat([t[~t.feature.isin(("const", *PLOT_EXCLUDE))] for t in tbls])
    xlim = (allrows["OR"].min() * 0.82, allrows["OR"].max() * 1.22)
    fig, axes = plt.subplots(1, len(order), figsize=(4.4 * len(order), 11), sharey=True)
    for j, okey in enumerate(order):
        ax = axes[j]
        _draw(ax, tmap[okey], show_labels=(j == 0), headers=(j == 0), xlim=xlim)
        ax.set_title(okey, fontsize=11)
        ax.set_xlabel("adjusted OR (log)")
    fig.suptitle("Parsimonious model — adjusted ORs across outcomes  "
                 "(rows grouped: Adjusters → Sleep study → EHR → Questionnaire; "
                 "blue=higher / orange=lower adherence, filled=significant)", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(path, dpi=150, bbox_inches="tight"); plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(OUT / "run.log", encoding="utf-8")])
    X = pd.read_parquet(IMP / "X_15k_ins.parquet").reset_index(drop=True)
    Xt = pd.read_parquet(IMP / "X_15k_ins_temp.parquet").reset_index(drop=True)
    D, Dt = build_design(X), build_design(Xt)
    log.info("design: %d predictors, n=%d (temporal %d)", D.shape[1], len(D), len(Dt))
    assert not D.isna().any().any(), "NaN in design"

    all_tbls, perf = [], []
    for okey, ycol in OUTCOMES:
        y = pd.read_parquet(IMP / f"y_15k_ins_{okey}.parquet").iloc[:, 0].to_numpy().astype(int)
        yt = pd.read_parquet(IMP / f"y_15k_ins_{okey}_temp.parquet").iloc[:, 0].to_numpy().astype(int)
        tbl = fit_one(D, Dt, y, yt, okey)
        tbl.to_csv(OUT / f"parsimonious_{okey}_or.csv", index=False)
        forest(tbl, okey, OUT / f"parsimonious_{okey}_forest.png")
        a = tbl.attrs["auc"]
        perf.append({"outcome": okey, "n": a["n"], "n_temporal": a["n_temp"],
                     "cv_auc": round(a["cv"][0], 4), "cv_lo": round(a["cv"][1], 4), "cv_hi": round(a["cv"][2], 4),
                     "temporal_auc": round(a["temporal"][0], 4), "temporal_lo": round(a["temporal"][1], 4),
                     "temporal_hi": round(a["temporal"][2], 4)})
        all_tbls.append(tbl)
        log.info("[%s] CV AUC=%.3f temporal AUC=%.3f; %d unstable SEs",
                 okey, a["cv"][0], a["temporal"][0], int(tbl["se_unstable"].sum()))
    long = pd.concat(all_tbls, ignore_index=True)
    long.to_csv(OUT / "parsimonious_all_or_long.csv", index=False)
    pd.DataFrame(perf).to_csv(OUT / "parsimonious_performance.csv", index=False)
    # exposure OR matrix across outcomes (OR (q-star))
    exp = long[long.role == "exposure"].copy()
    piv = exp.pivot(index="feature", columns="outcome", values="OR").round(3)
    piv.to_csv(OUT / "parsimonious_exposure_OR_matrix.csv")
    combined_forest(all_tbls, OUT / "parsimonious_combined_forest.png")
    log.info("done -> %s", OUT)


if __name__ == "__main__":
    main()
