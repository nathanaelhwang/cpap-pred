"""Incremental (sequential-adjustment) logistic regression — final_v4, 15k cohort.

Companion to `association_design.py`. Instead of one model with all 23 exposures
competing, this fits ONE model per exposure:

    base        = adjusters only
    base + E    = adjusters + a single exposure E

and reports, per exposure and per outcome:
  * adjusted OR of E (adjusted for the CONFOUNDER set only, not the other exposures)
  * likelihood-ratio test of E over base (the powered "did E add signal" statistic)
  * change in AUC, base -> base+E, on 5-fold CV (in-cohort) + an external eval set
    (the eval delta gets a paired bootstrap 95% CI).

Two evaluation modes (CLI: `--eval {temporal,holdout,both}`, default both):
  * temporal : fit on the FULL 15k standard cohort, evaluate on the temporal cohort.
               ORs/LR use the full cohort (max inference power). Files: no suffix,
               columns/plots tagged 'temp'.
  * holdout  : stratified 80/20 split (seed 42, matches the project's logreg/XGB 15k
               test split -> SAME held-out patients). Fit base & base+E on the 80%
               TRAIN, evaluate dAUC on the 20% TEST; ORs/LR come from the TRAIN fit
               (internally consistent held-out design). Files: '_test' suffix,
               columns/plots tagged 'test'.

Exposure ORs here are generally LARGER than the full parsimonious model's, because
correlated exposures (AHI / STOP1 / STOP3 ...) no longer compete — this is the
partially-adjusted (confounder-only) association, by design. dAUC alone is weak for a
single predictor, so the LR test carries the inference and dAUC reports the magnitude.

The two two-part hurdle pairs (insomnia_bin+insomnia_days_supply, med_bin+med_adherence)
enter TOGETHER as one 2-df exposure, matching the parsimonious spec.

Reuses run_parsimonious_v4 for the design build + scaling so the adjuster/exposure
standardization is byte-identical to the parsimonious model.

Outputs -> results/logistic-regression/incremental/.
Run: conda run -n myenv2 python -m phase1_baseline_associations.incremental_regression [--eval both|temporal|holdout]
"""
from __future__ import annotations
import logging, sys
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd
import statsmodels.api as sm
from scipy.stats import chi2
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from statsmodels.stats.multitest import multipletests

import phase1_baseline_associations.association_design as P  # design build, helpers, IMP, OUTCOMES, ROLE/DOMAIN/COLS

OUT = Path(__file__).resolve().parents[1] / "results/logistic-regression/incremental"
SEED, N_BOOT = P.SEED, P.N_BOOT
log = logging.getLogger("incremental")

# eval-mode metadata: tag drives column/plot naming, sfx the filenames, label the titles
MODES = {
    "temporal": {"tag": "temp", "sfx": "", "eval_label": "temporal", "fit_note": "fit on full 15k"},
    "holdout":  {"tag": "test", "sfx": "_test", "eval_label": "held-out test", "fit_note": "fit on 80% train"},
}

ADJ = [c for c in P.COLS if P.ROLE[c] == "adjust"]           # the base model (15 terms)
EXP = [c for c in P.COLS if P.ROLE[c] == "exposure"]         # 23 exposure terms
# hurdle pairs enter together as one 2-df slot
PAIR_OF = {"insomnia_bin": ("insomnia", "insomnia_days_supply"),
           "med_bin": ("med", "med_adherence")}
_SKIP = {v[1] for v in PAIR_OF.values()}


def build_slots() -> list[tuple[str, list[str]]]:
    """Exposure 'slots' in SPEC order; hurdle pairs collapsed to one 2-term slot."""
    slots = []
    for c in EXP:
        if c in _SKIP:
            continue
        if c in PAIR_OF:
            sid, partner = PAIR_OF[c]
            slots.append((sid, [c, partner]))
        else:
            slots.append((c, [c]))
    return slots


SLOTS = build_slots()  # 21 slots


def _fit(Xdf: pd.DataFrame, y: np.ndarray):
    return sm.GLM(y, sm.add_constant(Xdf, has_constant="add"), family=sm.families.Binomial()).fit()


def _predict(res, Xdf: pd.DataFrame) -> np.ndarray:
    return np.asarray(res.predict(sm.add_constant(Xdf, has_constant="add")), float)


def cv_oof(Xdf: pd.DataFrame, y: np.ndarray, skf: StratifiedKFold) -> np.ndarray:
    oof = np.zeros(len(y))
    for tr, va in skf.split(Xdf, y):
        r = _fit(Xdf.iloc[tr], y[tr])
        oof[va] = _predict(r, Xdf.iloc[va])
    return oof


def paired_delta_auc_ci(y, p_base, p_exp, seed=SEED):
    """Stratified paired bootstrap of AUC(base+E) - AUC(base) on the SAME rows."""
    y = np.asarray(y).astype(int); p_base = np.asarray(p_base, float); p_exp = np.asarray(p_exp, float)
    d = roc_auc_score(y, p_exp) - roc_auc_score(y, p_base)
    rng = np.random.default_rng(seed)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    b = np.empty(N_BOOT)
    for i in range(N_BOOT):
        idx = np.concatenate([rng.choice(pos, len(pos), True), rng.choice(neg, len(neg), True)])
        b[i] = roc_auc_score(y[idx], p_exp[idx]) - roc_auc_score(y[idx], p_base[idx])
    return d, float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def run_outcome(Dfit, Deval, cont, yfit, yeval, okey, skf, tag):
    """Fit base & base+E on (Dfit, yfit); evaluate dAUC on (Deval, yeval).

    tag names the eval columns (e.g. 'temp' -> base_auc_temp, dAUC_temp, ...).
    Returns (slot_rows, term_rows, base_or_df, base_perf).
    """
    Db, Dbe = Dfit[ADJ], Deval[ADJ]
    base = _fit(Db, yfit)
    base_oof = cv_oof(Db, yfit, skf)
    base_auc_cv = float(roc_auc_score(yfit, base_oof))
    base_ep = _predict(base, Dbe)
    base_auc_ev, bev_lo, bev_hi = P.bootstrap_auc_ci(yeval, base_ep)

    base_or = _or_rows(base, ADJ, cont, okey, kind="adjuster")

    slot_rows, term_rows = [], []
    for sid, cols in SLOTS:
        Xf = pd.concat([Db, Dfit[cols]], axis=1)
        Xfe = pd.concat([Dbe, Deval[cols]], axis=1)
        full = _fit(Xf, yfit)

        lr_stat = float(2.0 * (full.llf - base.llf))
        lr_df = len(cols)
        lr_p = float(chi2.sf(lr_stat, lr_df))

        exp_oof = cv_oof(Xf, yfit, skf)
        exp_auc_cv = float(roc_auc_score(yfit, exp_oof))
        exp_ep = _predict(full, Xfe)
        exp_auc_ev = float(roc_auc_score(yeval, exp_ep))
        d_ev, d_lo, d_hi = paired_delta_auc_ci(yeval, base_ep, exp_ep)

        domain = P.DOMAIN[cols[0]]
        se_bad = int(sum(not np.isfinite(full.bse[c]) for c in cols))
        slot_rows.append({
            "outcome": okey, "slot": sid, "domain": domain, "n_terms": lr_df,
            "lr_chi2": round(lr_stat, 4), "lr_df": lr_df, "lr_p": lr_p,
            "base_auc_cv": round(base_auc_cv, 4), "exp_auc_cv": round(exp_auc_cv, 4),
            "dAUC_cv": round(exp_auc_cv - base_auc_cv, 5),
            f"base_auc_{tag}": round(base_auc_ev, 4), f"exp_auc_{tag}": round(exp_auc_ev, 4),
            f"dAUC_{tag}": round(d_ev, 5), f"dAUC_{tag}_lo": round(d_lo, 5), f"dAUC_{tag}_hi": round(d_hi, 5),
            f"dAUC_{tag}_sig": bool(d_lo > 0 or d_hi < 0), "se_unstable": se_bad,
        })
        term_rows.extend(_or_rows(full, cols, cont, okey, kind="exposure", slot=sid))

    base_perf = {"outcome": okey, "n_fit": len(yfit), "n_eval": len(yeval),
                 "base_auc_cv": round(base_auc_cv, 4),
                 f"base_auc_{tag}": round(base_auc_ev, 4),
                 f"base_{tag}_lo": round(bev_lo, 4), f"base_{tag}_hi": round(bev_hi, 4)}
    return slot_rows, term_rows, pd.DataFrame(base_or), base_perf


def _or_rows(res, cols, cont, okey, kind, slot=None):
    ci = res.conf_int()
    out = []
    for c in cols:
        coef, se = float(res.params[c]), float(res.bse[c])
        out.append({"outcome": okey, "slot": slot if slot else c, "feature": c,
                    "kind": kind, "domain": P.DOMAIN.get(c, ""),
                    "scale": "per_1SD" if c in cont else "per_unit_vs_ref",
                    "OR": round(float(np.exp(coef)), 4),
                    "OR_ci_low": round(float(np.exp(ci.loc[c, 0])), 4),
                    "OR_ci_high": round(float(np.exp(ci.loc[c, 1])), 4),
                    "wald_p": float(res.pvalues[c]), "se_unstable": not np.isfinite(se)})
    return out


# ---- plots -------------------------------------------------------------------
DOMAIN_LABEL = {"sleep": "Sleep study", "ehr": "EHR", "quest": "Questionnaire"}
DOM_ORDER = ["sleep", "ehr", "quest"]
GAP = 1.4


def _yorder(items_with_dom):
    """items = [(key, domain), ...] in slot order -> {key: y}, [(domlabel, top, bot)]."""
    pos, spans, cur = {}, [], 0.0
    for dom in DOM_ORDER:
        here = [k for k, d in items_with_dom if d == dom]
        if not here:
            continue
        if pos:
            cur += GAP
        top = cur
        for k in here:
            pos[k] = cur; cur += 1.0
        spans.append((DOMAIN_LABEL[dom], top, cur - 1.0))
    return pos, spans, cur - 1.0


def daus_forest(slot_df: pd.DataFrame, okeys, path, tag, eval_label):
    """dAUC (eval) per exposure slot, one panel per outcome, shared grouped rows."""
    lo, hi, pt = f"dAUC_{tag}_lo", f"dAUC_{tag}_hi", f"dAUC_{tag}"
    items = [(s, P.DOMAIN[cols[0]]) for s, cols in SLOTS]
    pos, spans, total = _yorder(items)
    alld = slot_df[[lo, hi, pt]].to_numpy()
    xlo, xhi = alld.min() * 1.15, alld.max() * 1.15
    fig, axes = plt.subplots(1, len(okeys), figsize=(3.7 * len(okeys), 9.5), sharey=True)
    if len(okeys) == 1:
        axes = [axes]
    for ax, okey in zip(axes, okeys):
        t = slot_df[slot_df.outcome == okey].set_index("slot")
        for s, yv in pos.items():
            r = t.loc[s]
            col = "#2c7fb8" if r[pt] >= 0 else "#d95f0e"
            ax.hlines(-yv, r[lo], r[hi], color=col, alpha=.5, lw=1.6)
            sig = r["lr_q"] < 0.05
            ax.scatter(r[pt], -yv, s=48 if sig else 20, c=col,
                       edgecolor="k", linewidth=.8 if sig else 0, zorder=3)
        ax.axvline(0, color="k", ls="--", lw=1, alpha=.6)
        ax.set_ylim(-total - 1, GAP + 1.2); ax.set_xlim(xlo, xhi)
        ax.set_title(okey, fontsize=11); ax.set_xlabel(f"Δ {eval_label} AUC")
        for i, (bn, top, bot) in enumerate(spans):
            if i > 0:
                ax.axhline(-top + 0.9, color="grey", lw=.6, alpha=.45)
        ax.set_yticks([-v for v in pos.values()])
        ax.set_yticklabels(list(pos.keys()), fontsize=8)
    for (bn, top, bot) in spans:
        axes[0].annotate(bn.upper(), xy=(0.01, -top + 1.12), xycoords=("axes fraction", "data"),
                         ha="left", va="center", fontsize=8.5, fontweight="bold", color="#555")
    fig.suptitle(f"Incremental value — Δ {eval_label} AUC of each exposure over the adjuster base\n"
                 "(filled = LR-test FDR-q<0.05; whiskers = paired bootstrap 95% CI)", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(path, dpi=150, bbox_inches="tight"); plt.close(fig)


def or_forest(term_df: pd.DataFrame, slot_df: pd.DataFrame, okeys, path, fit_note):
    """Partially-adjusted exposure ORs, one panel per outcome, shared grouped rows."""
    term_items = []
    for s, cols in SLOTS:
        for c in cols:
            term_items.append((c, P.DOMAIN[c]))
    pos, spans, total = _yorder(term_items)
    qmap = {(r.outcome, r.slot): r.lr_q for r in slot_df.itertuples()}
    slot_of = {c: s for s, cols in SLOTS for c in cols}
    plotted = term_df[np.isfinite(term_df.OR_ci_high) & (term_df.OR_ci_high < 50)]
    xlo, xhi = plotted.OR_ci_low.min() * 0.9, plotted.OR_ci_high.max() * 1.1
    fig, axes = plt.subplots(1, len(okeys), figsize=(3.7 * len(okeys), 9.5), sharey=True)
    if len(okeys) == 1:
        axes = [axes]
    for ax, okey in zip(axes, okeys):
        t = term_df[term_df.outcome == okey].set_index("feature")
        for f, yv in pos.items():
            r = t.loc[f]
            if not np.isfinite(r["OR_ci_high"]) or r["OR_ci_low"] <= 0 or r["OR"] <= 0:
                ax.text(0.02, -yv, "Unbounded CI", transform=ax.get_yaxis_transform(),
                        va="center", fontsize=7, color="#777")
                continue
            col = "#2c7fb8" if r["OR"] > 1 else "#d95f0e"
            sig = qmap.get((okey, slot_of[f]), 1.0) < 0.05
            ax.hlines(-yv, r["OR_ci_low"], min(r["OR_ci_high"], xhi), color=col, alpha=.5, lw=1.6)
            ax.scatter(r["OR"], -yv, s=48 if sig else 20, c=col,
                       edgecolor="k", linewidth=.8 if sig else 0, zorder=3)
        ax.axvline(1, color="k", ls="--", lw=1, alpha=.6)
        ax.set_xscale("log"); ax.set_ylim(-total - 1, GAP + 1.2); ax.set_xlim(xlo, xhi)
        ax.set_title(okey, fontsize=11); ax.set_xlabel("adjusted OR (log)")
        for i, (bn, top, bot) in enumerate(spans):
            if i > 0:
                ax.axhline(-top + 0.9, color="grey", lw=.6, alpha=.45)
        ax.set_yticks([-v for v in pos.values()])
        ax.set_yticklabels(list(pos.keys()), fontsize=8)
    for (bn, top, bot) in spans:
        axes[0].annotate(bn.upper(), xy=(0.01, -top + 1.12), xycoords=("axes fraction", "data"),
                         ha="left", va="center", fontsize=8.5, fontweight="bold", color="#555")
    fig.suptitle(f"Partially-adjusted exposure ORs ({fit_note}; adjusters + one exposure at a time)\n"
                 "(filled = LR-test FDR-q<0.05; blue=higher / orange=lower adherence)", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(path, dpi=150, bbox_inches="tight"); plt.close(fig)


def run_mode(mode, Dz, Dzt, cont, ydata):
    """ydata: {okey: (y, yt)}. Runs one eval mode end-to-end and writes its outputs."""
    m = MODES[mode]; tag, sfx = m["tag"], m["sfx"]
    skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
    okeys = [o for o, _ in P.OUTCOMES]
    all_slots, all_terms, perf = [], [], []
    for okey, _ in P.OUTCOMES:
        y, yt = ydata[okey]
        if mode == "temporal":
            Dfit, Deval, yfit, yeval = Dz, Dzt, y, yt
        else:  # holdout: 80/20 stratified split of the standard cohort (seed 42)
            tr, te = train_test_split(np.arange(len(y)), test_size=0.2, stratify=y, random_state=SEED)
            Dfit, Deval, yfit, yeval = Dz.iloc[tr], Dz.iloc[te], y[tr], y[te]
        srows, trows, base_or, bperf = run_outcome(Dfit, Deval, cont, yfit, yeval, okey, skf, tag)
        sdf = pd.DataFrame(srows)
        sdf["lr_q"] = multipletests(sdf["lr_p"], method="fdr_bh")[1]   # FDR over the 21 slots
        sdf.to_csv(OUT / f"incremental_{okey}{sfx}_slots.csv", index=False)
        pd.DataFrame(trows).to_csv(OUT / f"incremental_{okey}{sfx}_terms.csv", index=False)
        base_or.to_csv(OUT / f"incremental_{okey}{sfx}_base_or.csv", index=False)
        all_slots.append(sdf); all_terms.append(pd.DataFrame(trows)); perf.append(bperf)
        nsig = int((sdf.lr_q < 0.05).sum())
        log.info("[%s/%s] base CV=%.3f %s=%.3f | %d/%d slots FDR-sig | dAUC_cv max=%.4f | dAUC_%s max=%.4f",
                 mode, okey, bperf["base_auc_cv"], tag, bperf[f"base_auc_{tag}"], nsig, len(SLOTS),
                 sdf.dAUC_cv.max(), tag, sdf[f"dAUC_{tag}"].max())

    slot_long = pd.concat(all_slots, ignore_index=True)
    term_long = pd.concat(all_terms, ignore_index=True)
    slot_long.to_csv(OUT / f"incremental_all_slots{sfx}_long.csv", index=False)
    term_long.to_csv(OUT / f"incremental_all_terms{sfx}_long.csv", index=False)
    pd.DataFrame(perf).to_csv(OUT / f"incremental_base_performance{sfx}.csv", index=False)

    # matrices across outcomes
    slot_long.pivot(index="slot", columns="outcome", values=f"dAUC_{tag}").to_csv(OUT / f"incremental_dAUC_{tag}_matrix.csv")
    slot_long.pivot(index="slot", columns="outcome", values="dAUC_cv").to_csv(OUT / f"incremental_dAUC_cv{sfx}_matrix.csv")
    slot_long.pivot(index="slot", columns="outcome", values="lr_q").round(4).to_csv(OUT / f"incremental_lr_q{sfx}_matrix.csv")
    single = term_long[term_long.slot == term_long.feature]
    single.pivot(index="feature", columns="outcome", values="OR").to_csv(OUT / f"incremental_OR{sfx}_matrix.csv")

    daus_forest(slot_long, okeys, OUT / f"incremental_dAUC{sfx}_combined.png", tag, m["eval_label"])
    or_forest(term_long, slot_long, okeys, OUT / f"incremental_OR{sfx}_combined.png", m["fit_note"])
    log.info("[%s] done", mode)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(OUT / "run.log", encoding="utf-8")])
    arg = sys.argv[sys.argv.index("--eval") + 1] if "--eval" in sys.argv else "both"
    modes = {"both": ["temporal", "holdout"], "temporal": ["temporal"], "holdout": ["holdout"]}[arg]

    X = pd.read_parquet(P.IMP / "X_15k_ins.parquet").reset_index(drop=True)
    Xt = pd.read_parquet(P.IMP / "X_15k_ins_temp.parquet").reset_index(drop=True)
    D, Dt = P.build_design(X), P.build_design(Xt)
    assert not D.isna().any().any(), "NaN in design"

    # standardize continuous exactly as run_parsimonious_v4.fit_one (mu/sd fit on standard)
    cont = [c for c in D.columns if not P.is_binary(D[c].to_numpy())]
    mu, sd = D[cont].mean(), D[cont].std(ddof=0).replace(0, 1)
    Dz, Dzt = D.copy(), Dt.copy()
    Dz[cont] = (D[cont] - mu) / sd
    Dzt[cont] = (Dt[cont] - mu) / sd
    log.info("base=%d adjusters, %d exposure slots, n=%d (temporal %d); modes=%s",
             len(ADJ), len(SLOTS), len(D), len(Dt), modes)

    ydata = {}
    for okey, _ in P.OUTCOMES:
        y = pd.read_parquet(P.IMP / f"y_15k_ins_{okey}.parquet").iloc[:, 0].to_numpy().astype(int)
        yt = pd.read_parquet(P.IMP / f"y_15k_ins_{okey}_temp.parquet").iloc[:, 0].to_numpy().astype(int)
        ydata[okey] = (y, yt)

    for mode in modes:
        run_mode(mode, Dz, Dzt, cont, ydata)
    log.info("all done -> %s", OUT)


if __name__ == "__main__":
    main()
