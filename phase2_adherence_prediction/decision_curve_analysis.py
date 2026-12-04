"""Decision curve analysis for the final_v4 models: XGBoost vs logistic regression.

Orientation: the models predict P(adherent), but the clinical decision is whether to
deliver an adherence-support intervention to patients at risk of NON-adherence. We
therefore flip once, up front -- y' = 1 - y_true, p' = 1 - y_pred_proba -- and run
standard DCA on (y', p'). The flip is exact: AUC and calibration are preserved under
p -> 1 - p, so nothing is refit. "Treat all" = intervene on every patient. Every
prevalence / min_p / max_p written here is on the NON-ADHERENCE scale, and is therefore
1 - the corresponding number in the performance summaries.

The two model families are evaluated on the IDENTICAL held-out test split -- same
patients, row for row, same labels (both pipelines use train_test_split(test_size=0.2,
stratify=y, random_state=42) over frames in the same row order; verified by matching
row_id and y_true). The comparison is therefore paired, and the XGBoost-minus-logistic
difference gets a paired bootstrap CI: one patient resample applied to both models, so
the shared prevalence noise cancels instead of being double-counted.

Caveat worth stating in any writeup: the two families do not see identical inputs.
XGBoost trains on the raw final_v4 frames with NaN handled natively; logistic regression
trains on the KNN-imputed final_v4_imputed frames after reference-dropping, near-constant
removal and VIF pruning. This compares the two pipelines as built, not two algorithms on
one design matrix.

Net benefit (Vickers & Elkin 2006), decision rule "intervene if p' >= pt":
    NB_model(pt) = TP/n - (FP/n) * pt/(1-pt)
    NB_all(pt)   = rho - (1-rho) * pt/(1-pt)          rho = P(non-adherent)
    NB_none(pt)  = 0
The denominator is always n (the whole cohort). Curves are never clamped -- only the
y-axis is truncated for display, and every threshold band where NB_model < 0 (the model
does net harm relative to intervening on nobody) is reported in the summary.

Raw net benefit is NOT comparable across cohorts with different event prevalence, so the
cross-cohort figure plots net benefit gained over intervening on all.

Inputs : results/tree-based/predicted_proba/v4_model_{xgb_key}_{outcome}_test_proba.csv
         results/logistic-regression/predicted_proba/v4_{lr_key}_{outcome}_test_proba.csv
         (the latter produced by phase2_adherence_prediction/export_logistic_predictions.py)
Outputs: images/dca/v4_dca_model_{cohort}_{outcome}.png   (12 single panels)
         images/dca/v4_dca_grid.png                       (3 cohorts x 4 outcomes)
         images/dca/v4_dca_gain_over_treat_all.png        (cross-cohort, both families)
         images/dca/v4_dca_xgb_vs_logreg.png              (paired head-to-head, CI bands)
         results/tree-based/dca/v4_dca_{cohort}_{outcome}_curve.csv
         results/tree-based/dca/v4_dca_summary.csv

Run: conda run -n myenv2 python -m phase2_adherence_prediction.decision_curve_analysis
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
XGB_PROBA = ROOT / "results" / "tree-based" / "predicted_proba"
LR_PROBA = ROOT / "results" / "logistic-regression" / "predicted_proba"
OUT_CSV_DIR = ROOT / "results" / "tree-based" / "dca"
OUT_IMG_DIR = ROOT / "images" / "dca"

SEED, N_BOOT = 42, 2000
# The implemented rule is literally "p >= pt - TOL", so a value conceptually equal to the
# grid point still treats. Inert on this data (it changes no patient's status anywhere).
TOL = 1e-10
GRID = np.round(np.arange(0.0, 0.9901, 0.005), 5)  # never include pt = 1 (odds undefined)
REPORT_TS = (0.30, 0.40, 0.50, 0.60, 0.70, 0.80)
MARGIN = 0.01  # decision-relevant net-benefit margin: 1 net true positive per 100 patients
DEGENERATE_FRAC = 0.01  # flag thresholds where a model flags <1% or >99% of the cohort

# Cohort key (accurate final_v4 size) -> the two pipelines' artifact keys + labels.
# Both pipelines use the current cohort keys.
COHORTS: dict[str, dict] = {
    "74k": {"xgb": "74k", "lr": "74k", "label": "EHR + sleep (74k)", "cohort_n": "74,462"},
    "15k": {"xgb": "15k", "lr": "15k", "label": "+ questionnaire (15k)", "cohort_n": "14,906"},
    "15k_noquest": {"xgb": "15k_noquest", "lr": "15k_noquest",
                    "label": "EHR-only, same 15k", "cohort_n": "14,906"},
}
# Outcome labels are stated as the EVENT WE INTERVENE ON, i.e. the flipped direction.
OUTCOMES: dict[str, str] = {
    "cms": "Failure of CMS 90-day adherence",
    "1yr_any": "No PAP use at 1 year",
    "1yr_2h": "1-year use < 2 h/night",
    "1yr_4h": "1-year use < 4 h/night",
}
MODELS = {"xgb": "XGBoost", "lr": "Logistic regression"}

# dataviz reference palette, categorical slots 1-3 (light surface).
SERIES = ["#2a78d6", "#008300", "#e87ba4"]
MODEL_C = {"xgb": SERIES[0], "lr": SERIES[1]}
INK, MUTED, GRID_C, SUBTLE = "#0b0b0b", "#898781", "#e1e0d9", "#52514e"

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Segoe UI", "DejaVu Sans"],
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": "#c3c2b7",
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.grid": True,
        "grid.color": GRID_C,
        "grid.linewidth": 0.8,
        "axes.axisbelow": True,
    }
)


# ---------------------------------------------------------------------------
# Net benefit
# ---------------------------------------------------------------------------
def net_benefit(y: np.ndarray, p: np.ndarray, thresholds: np.ndarray) -> dict[str, np.ndarray]:
    """Net benefit of the model, of treat-all, and the counts behind them.

    y, p are already on the intervene-on-this-event orientation. Ties are handled by
    the ">=" rule: every patient at exactly pt crosses together, giving one vertical
    step -- this is correct and must not be jittered away.
    """
    n = len(y)
    order = np.argsort(-p, kind="mergesort")
    ps, ys = p[order], y[order].astype(np.int64)
    cum_pos = np.concatenate([[0], np.cumsum(ys)])  # cum_pos[k] = TP if we treat the top k

    # k(pt) = #{p >= pt}. -ps is ascending, so this is a right-side searchsorted.
    k = np.searchsorted(-ps, -(thresholds - TOL), side="right")
    tp = cum_pos[k].astype(float)
    fp = k - tp

    w = thresholds / (1.0 - thresholds)  # harm:benefit exchange rate (odds at pt)
    rho = float(y.mean())
    nb_model = tp / n - (fp / n) * w
    nb_all = rho - (1.0 - rho) * w

    # Net reduction in interventions per 100 vs treating everyone; undefined at pt = 0.
    with np.errstate(divide="ignore", invalid="ignore"):
        nri = np.where(thresholds > 0, 100.0 * (nb_model - nb_all) / w, np.nan)

    return {
        "threshold": thresholds, "n_flagged": k.astype(float), "tp": tp, "fp": fp,
        "nb_model": nb_model, "nb_all": nb_all, "nb_none": np.zeros_like(thresholds),
        "net_reduction_in_interventions_per_100": nri,
    }


def check_identities(r: dict, y: np.ndarray, p: np.ndarray) -> None:
    """Assertions that pin both the counting AND the pt/(1-pt) exchange rate.

    The boundary identities alone are satisfied by any weight function, so they cannot
    catch a bug in w. The pt=0.5 checks do: there w == 1 exactly, which makes
    NB_model = (TP-FP)/n and NB_all = 2*rho - 1 exact closed forms.
    """
    n, rho = len(y), float(y.mean())
    g = r["threshold"]
    assert np.isclose(r["nb_model"][0], rho) and np.isclose(r["nb_all"][0], rho), \
        "NB(pt=0) must equal prevalence for both the model and treat-all"

    half = np.flatnonzero(g == 0.5)
    assert len(half) == 1, "grid must contain pt=0.5 for the exchange-rate check"
    i = int(half[0])
    assert np.isclose(r["nb_model"][i], (r["tp"][i] - r["fp"][i]) / n), \
        "at pt=0.5 the odds weight is 1, so NB_model must be (TP-FP)/n"
    assert np.isclose(r["nb_all"][i], 2 * rho - 1.0), \
        "at pt=0.5 treat-all must be 2*prevalence - 1"

    lo, hi = g <= p.min(), g > p.max()
    assert lo.any() and np.allclose(r["nb_model"][lo], r["nb_all"][lo]), \
        "below min(p) everyone is flagged, so the model must coincide with treat-all"
    assert hi.any() and np.allclose(r["nb_model"][hi], 0.0), \
        "above max(p) nobody is flagged, so the model must coincide with treat-none"


def contiguous_runs(mask: np.ndarray, thresholds: np.ndarray) -> list[tuple[float, float]]:
    """Threshold intervals where mask holds, as CONTIGUOUS runs.

    Reporting min-max over a non-contiguous qualifying set would advertise thresholds
    at which the model does not in fact qualify.
    """
    idx = np.flatnonzero(mask)
    if not len(idx):
        return []
    return [(float(thresholds[g[0]]), float(thresholds[g[-1]]))
            for g in np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1)]


def fmt_runs(runs: list[tuple[float, float]]) -> str:
    """Every run, never a min-max over a gappy set (which would assert untrue thresholds)."""
    return "; ".join(f"{a:.3f}-{b:.3f}" for a, b in runs) if runs else "none"


def bootstrap_paired(y: np.ndarray, px: np.ndarray, pl: np.ndarray,
                     thresholds: np.ndarray) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Percentile CIs from ONE patient resample applied to both models.

    Per Vickers et al. 2023 the CI belongs on the DIFFERENCE: a replicate with a low
    prevalence moves every curve together, so separate per-curve bands overstate the
    uncertainty about the comparison that matters. Resampling once and scoring both
    models on the same replicate makes the XGBoost-vs-logistic contrast paired, which
    is legitimate precisely because the two share an identical test set.
    """
    rng = np.random.default_rng(SEED)
    n, m = len(y), len(thresholds)
    acc = {k: np.empty((N_BOOT, m)) for k in
           ("xgb_vs_all", "xgb_vs_none", "lr_vs_all", "lr_vs_none", "xgb_vs_lr")}
    for b in range(N_BOOT):
        idx = rng.integers(0, n, n)
        yb = y[idx]
        rx = net_benefit(yb, px[idx], thresholds)
        rl = net_benefit(yb, pl[idx], thresholds)
        acc["xgb_vs_all"][b] = rx["nb_model"] - rx["nb_all"]
        acc["xgb_vs_none"][b] = rx["nb_model"]
        acc["lr_vs_all"][b] = rl["nb_model"] - rl["nb_all"]  # rl["nb_all"] == rx["nb_all"]
        acc["lr_vs_none"][b] = rl["nb_model"]
        acc["xgb_vs_lr"][b] = rx["nb_model"] - rl["nb_model"]
    return {k: (np.percentile(v, 2.5, axis=0), np.percentile(v, 97.5, axis=0))
            for k, v in acc.items()}


def load(cohort: str, outcome: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Both families' test probabilities for one cohort/outcome, aligned and flipped.

    Joined on row_id (the positional index into the source parquet) rather than assumed
    row order, and the labels are cross-checked -- if the two pipelines had drawn
    different test sets this would fail loudly instead of silently pairing strangers.
    """
    c = COHORTS[cohort]
    x = pd.read_csv(XGB_PROBA / f"v4_model_{c['xgb']}_{outcome}_test_proba.csv")
    lo = pd.read_csv(LR_PROBA / f"v4_{c['lr']}_{outcome}_test_proba.csv")
    m = x.merge(lo, on="row_id", how="inner", suffixes=("_xgb", "_lr"))
    assert len(m) == len(x) == len(lo), (
        f"{cohort}/{outcome}: test sets differ ({len(x)} xgb, {len(lo)} logreg, "
        f"{len(m)} shared row_ids) -- the comparison would not be paired")
    assert (m.y_true_xgb == m.y_true_lr).all(), \
        f"{cohort}/{outcome}: same row_ids but different labels between pipelines"

    y = 1 - m.y_true_xgb.to_numpy().astype(int)
    return y, 1.0 - m.y_pred_proba_xgb.to_numpy(float), 1.0 - m.y_pred_proba_lr.to_numpy(float)


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------
def frame(ax: plt.Axes, ymax: float, rho: float | None = None, xlim=(0.05, 0.95)) -> None:
    """Shared DCA frame: truncated y-axis, optional prevalence rule, recessive chrome."""
    if rho is not None:
        ax.axvline(rho, color=SUBTLE, lw=1.0, ls=(0, (1, 3)), zorder=1)
    ax.set_xlim(*xlim)
    ax.set_ylim(-0.05, ymax)
    ax.set_xlabel("Threshold probability of non-adherence")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def draw_curves(ax: plt.Axes, r: dict[str, dict]) -> None:
    """Both references, then both model curves. Dash patterns carry the references so
    identity never rests on colour alone."""
    ax.plot(GRID, r["xgb"]["nb_all"], color=SUBTLE, lw=1.5, ls=(0, (5, 3)),
            zorder=2, label="Intervene on all")
    ax.plot(GRID, r["xgb"]["nb_none"], color=MUTED, lw=1.6, zorder=4,
            label="Intervene on none")
    # zorder keeps XGBoost on top where the two near-coincident curves overlap (they
    # agree over most of the range); plot order keeps XGBoost first in the legend.
    for mk, z in (("xgb", 4), ("lr", 3)):
        ax.plot(GRID, r[mk]["nb_model"], color=MODEL_C[mk], lw=2, zorder=z, label=MODELS[mk])


def meta_line(m: dict) -> str:
    return (f"held-out test n={m['n']:,} · events {m['n_events']:,} "
            f"· prevalence {m['rho']:.1%} · max predicted risk "
            f"{m['max_p']['xgb']:.2f} XGB / {m['max_p']['lr']:.2f} LR")


def single_panel(cohort: str, outcome: str, r: dict[str, dict], m: dict) -> None:
    rho = m["rho"]
    fig, ax = plt.subplots(figsize=(5.9, 5.0), dpi=200)
    frame(ax, ymax=rho * 1.12, rho=rho)
    draw_curves(ax, r)
    ax.set_ylabel("Net benefit")
    sec = ax.secondary_yaxis("right", functions=(lambda v: v * 100, lambda v: v / 100))
    sec.set_ylabel("Net true positives per 100 patients", color=SUBTLE, fontsize=9)
    sec.tick_params(colors=MUTED, labelsize=8)

    # Two subtitle lines: a long single line overhangs the axes and makes the 12 panels
    # save at different canvas widths under bbox_inches="tight".
    ax.text(0, 1.145, OUTCOMES[outcome], transform=ax.transAxes, fontsize=13, va="bottom")
    ax.text(0, 1.075, f"{COHORTS[cohort]['label']} · cohort N={COHORTS[cohort]['cohort_n']}",
            transform=ax.transAxes, fontsize=8.5, color=SUBTLE, va="bottom")
    ax.text(0, 1.015, meta_line(m), transform=ax.transAxes, fontsize=8.5,
            color=SUBTLE, va="bottom")
    # White bbox: the treat-all line passes through this y at exactly this x-region.
    ax.text(rho, -0.048, f" prevalence {rho:.0%}", fontsize=7.5, color=SUBTLE,
            ha="left", va="bottom", zorder=5, bbox=dict(fc="white", ec="none", pad=1))
    leg = ax.legend(loc="upper right", frameon=False, fontsize=9, handlelength=2.0)
    leg._legend_box.align = "left"
    fig.tight_layout()
    fig.savefig(OUT_IMG_DIR / f"v4_dca_model_{cohort}_{outcome}.png", bbox_inches="tight")
    plt.close(fig)


def grid_figure(curves: dict, meta: dict) -> None:
    """3 cohorts (rows) x 4 outcomes (columns), both model families per panel.

    y-limits are shared DOWN each column, otherwise scaling every panel by its own
    prevalence cancels the between-cohort difference the column layout exists to show.
    """
    fig, axes = plt.subplots(len(COHORTS), len(OUTCOMES), figsize=(15.5, 12.0), dpi=200)
    for j, (outcome, outcome_label) in enumerate(OUTCOMES.items()):
        col_ymax = max(meta[(c, outcome)]["rho"] for c in COHORTS) * 1.12
        for i, cohort in enumerate(COHORTS):
            ax = axes[i, j]
            r, m = curves[(cohort, outcome)], meta[(cohort, outcome)]
            frame(ax, ymax=col_ymax, rho=m["rho"])
            draw_curves(ax, r)
            ax.text(0, 1.02,
                    f"n={m['n']:,} · events {m['n_events']:,} · prevalence {m['rho']:.1%}"
                    f" · max risk {m['max_p']['xgb']:.2f} XGB / {m['max_p']['lr']:.2f} LR",
                    transform=ax.transAxes, fontsize=7.5, color=SUBTLE, va="bottom")
            if i == 0:
                ax.set_title(outcome_label, fontsize=11.5, loc="left", pad=22)
            if j == 0:
                ax.set_ylabel(f"{COHORTS[cohort]['label']}\nNet benefit", fontsize=10)
            if i < len(COHORTS) - 1:
                ax.set_xlabel("")
            if i == 0 and j == 0:
                leg = ax.legend(loc="upper right", frameon=False, fontsize=8.5, handlelength=2.0)
                leg._legend_box.align = "left"
    fig.suptitle(
        "Decision curves — XGBoost vs logistic regression, net benefit of targeting "
        "adherence support at predicted non-adherence (final_v4, held-out test)",
        fontsize=14, x=0.02, ha="left",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    fig.savefig(OUT_IMG_DIR / "v4_dca_grid.png", bbox_inches="tight")
    plt.close(fig)


def gain_figure(curves: dict, meta: dict) -> None:
    """Cohorts and model families overlaid, as interventions avoided per 100 vs treat-all.

    Raw net benefit is NOT comparable across these cohorts: they have different
    non-adherence prevalence (and the 74k cohort is different patients), so plotted raw
    the 74k curves sit on top everywhere purely because its prevalence is higher, which
    inverts the true ranking. The difference NB_model - NB_all is the comparable
    quantity, but it diverges as treat-all falls to -inf. Dividing it by the odds
    pt/(1-pt) -- Vickers' net-reduction-in-interventions transform -- is the same
    comparison on a bounded, clinically readable scale.

    Each curve is drawn only where that model is non-degenerate, i.e. flags between 1%
    and 99% of the cohort. Below that band the rule IS "intervene on all" and above it
    the rule IS "intervene on nobody"; in neither case are the interventions it
    "avoids" the model's doing. In practice the left terminus of every curve is the
    >99% cut, not the <1% cut.
    """
    xlo, xhi = 0.05, 0.90
    style = {"xgb": "-", "lr": (0, (4, 2))}
    fig, axes = plt.subplots(1, len(OUTCOMES), figsize=(16.5, 4.9), dpi=200)
    for j, (outcome, outcome_label) in enumerate(OUTCOMES.items()):
        ax = axes[j]
        ax.set_xlim(xlo, xhi)
        ax.set_xlabel("Threshold probability of non-adherence")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.axhline(0.0, color=SUBTLE, lw=1.5, ls=(0, (5, 3)), zorder=2,
                   label="Intervene on all (baseline)")
        top = 0.0
        for k, cohort in enumerate(COHORTS):
            m = meta[(cohort, outcome)]
            ax.axvline(m["rho"], color=SERIES[k], lw=1.0, ls=(0, (1, 3)), alpha=0.5, zorder=1)
            for mk, mlabel in MODELS.items():
                r = curves[(cohort, outcome)][mk]
                live = ((r["n_flagged"] >= DEGENERATE_FRAC * m["n"])
                        & (r["n_flagged"] <= (1 - DEGENERATE_FRAC) * m["n"]))
                nri = np.where(live, r["net_reduction_in_interventions_per_100"], np.nan)
                vis = nri[(GRID >= xlo) & (GRID <= xhi)]  # scale to what is actually drawn
                if not np.all(np.isnan(vis)):
                    top = max(top, float(np.nanmax(vis)))
                ax.plot(GRID, nri, color=SERIES[k], lw=1.9, ls=style[mk], zorder=3,
                        label=f"{COHORTS[cohort]['label']} — {mlabel}")
        ax.set_ylim(-1.0, top * 1.42)
        ax.set_title(outcome_label, fontsize=11, loc="left", pad=8)
        if j == 0:
            ax.set_ylabel("Interventions avoided per 100\n(vs intervening on all)", fontsize=9.5)
        leg = ax.legend(loc="upper left", frameon=False, fontsize=7, handlelength=2.4)
        leg._legend_box.align = "left"
    fig.suptitle(
        "Cross-cohort and cross-model comparison — support interventions avoided per 100 "
        "patients relative to intervening on all, at no cost in missed non-adherence "
        "(final_v4, held-out test).\nColour = cohort; solid = XGBoost, dashed = logistic "
        "regression (note: colour means cohort here, but model family in the single-panel "
        "and grid figures). Raw net benefit is not comparable across cohorts with different "
        "prevalence; dotted rules mark each cohort's prevalence, and each curve is drawn "
        "only where its model flags between 1% and 99% of patients.\nCompares the two "
        "pipelines as built — XGBoost on raw features with native NaN, logistic regression "
        "on KNN-imputed, VIF-pruned features — not two algorithms on one design matrix.",
        fontsize=10, x=0.012, ha="left",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.85))
    fig.savefig(OUT_IMG_DIR / "v4_dca_gain_over_treat_all.png", bbox_inches="tight")
    plt.close(fig)


def head_to_head_figure(curves: dict, meta: dict, cis: dict) -> None:
    """Paired XGBoost-minus-logistic net benefit with a 95% bootstrap band.

    Both families are scored on the identical patients, so this difference is a
    within-patient contrast and the band comes from resampling patients once per
    replicate and scoring both models on it. Above zero favours XGBoost.
    """
    xlo, xhi = 0.05, 0.90
    win = (GRID >= xlo) & (GRID <= xhi)
    # One shared y-scale: all four panels plot the SAME quantity in the same units, so an
    # independent per-panel scale would make a +0.02 difference look large in one outcome
    # and small in another. Bound it by the CI bands over the drawn window.
    ymin = min(cis[(c, o)]["xgb_vs_lr"][0][win].min() for c in COHORTS for o in OUTCOMES)
    ymax = max(cis[(c, o)]["xgb_vs_lr"][1][win].max() for c in COHORTS for o in OUTCOMES)
    pad = 0.05 * (ymax - ymin)

    fig, axes = plt.subplots(1, len(OUTCOMES), figsize=(16.5, 4.6), dpi=200, sharey=True)
    for j, (outcome, outcome_label) in enumerate(OUTCOMES.items()):
        ax = axes[j]
        ax.set_xlim(xlo, xhi)
        ax.set_ylim(ymin - pad, ymax + pad)
        ax.set_xlabel("Threshold probability of non-adherence")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.axhline(0.0, color=MUTED, lw=1.6, zorder=4)
        for k, cohort in enumerate(COHORTS):
            d = (curves[(cohort, outcome)]["xgb"]["nb_model"]
                 - curves[(cohort, outcome)]["lr"]["nb_model"])
            lo, hi = cis[(cohort, outcome)]["xgb_vs_lr"]
            ax.fill_between(GRID, lo, hi, color=SERIES[k], alpha=0.13, lw=0, zorder=2)
            ax.plot(GRID, d, color=SERIES[k], lw=2, zorder=3,
                    label=COHORTS[cohort]["label"])
            ax.axvline(meta[(cohort, outcome)]["rho"], color=SERIES[k], lw=1.0,
                       ls=(0, (1, 3)), alpha=0.5, zorder=1)
        ax.set_title(outcome_label, fontsize=11, loc="left", pad=8)
        if j == 0:
            ax.set_ylabel("Net benefit difference\nXGBoost − logistic regression", fontsize=9.5)
            ax.text(0.03, 0.97, "↑ XGBoost better", transform=ax.transAxes, fontsize=8,
                    color=SUBTLE, va="top")
            ax.text(0.03, 0.03, "↓ logistic regression better", transform=ax.transAxes,
                    fontsize=8, color=SUBTLE, va="bottom")
            leg = ax.legend(loc="upper left", frameon=False, fontsize=8, handlelength=2.0,
                            bbox_to_anchor=(0.0, 0.90))
            leg._legend_box.align = "left"
    fig.suptitle(
        "Head-to-head: XGBoost minus logistic regression net benefit, paired on the "
        "identical held-out test patients (final_v4). Colour = cohort; shared y-scale.\n"
        "Bands are 95% percentile CIs from 2,000 patient resamples scored on both models; "
        "above zero favours XGBoost. Dotted rules mark each cohort's non-adherence "
        "prevalence.\nCompares the two pipelines as built — XGBoost on raw features with "
        "native NaN, logistic regression on KNN-imputed, VIF-pruned features — not two "
        "algorithms on one design matrix.",
        fontsize=10, x=0.012, ha="left",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.84))
    fig.savefig(OUT_IMG_DIR / "v4_dca_xgb_vs_logreg.png", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
def main() -> None:
    OUT_CSV_DIR.mkdir(parents=True, exist_ok=True)
    OUT_IMG_DIR.mkdir(parents=True, exist_ok=True)

    curves: dict[tuple[str, str], dict] = {}
    meta: dict[tuple[str, str], dict] = {}
    cis: dict[tuple[str, str], dict] = {}
    summary_rows: list[dict] = []

    for cohort in COHORTS:
        for outcome in OUTCOMES:
            y, px, pl = load(cohort, outcome)
            n, rho = len(y), float(y.mean())
            p = {"xgb": px, "lr": pl}
            r = {mk: net_benefit(y, p[mk], GRID) for mk in MODELS}
            for mk in MODELS:
                check_identities(r[mk], y, p[mk])

            ci = bootstrap_paired(y, px, pl, GRID)
            curves[(cohort, outcome)] = r
            cis[(cohort, outcome)] = ci
            meta[(cohort, outcome)] = {
                "n": n, "n_events": int(y.sum()), "rho": rho,
                "max_p": {mk: float(p[mk].max()) for mk in MODELS},
            }

            # Where does each model beat BOTH references by a decision-relevant margin,
            # and where does it do net harm? Contiguous runs, never min-max of a gappy set.
            useful = {mk: contiguous_runs(
                (r[mk]["nb_model"] > r[mk]["nb_all"] + MARGIN) & (r[mk]["nb_model"] > MARGIN),
                GRID) for mk in MODELS}
            harm = {mk: contiguous_runs(r[mk]["nb_model"] < -1e-12, GRID) for mk in MODELS}
            # Where does the paired XGBoost-vs-logistic difference exclude zero?
            xgb_wins = contiguous_runs(ci["xgb_vs_lr"][0] > 0, GRID)
            lr_wins = contiguous_runs(ci["xgb_vs_lr"][1] < 0, GRID)

            out = pd.DataFrame({
                "threshold": GRID, "nb_all": r["xgb"]["nb_all"], "nb_none": r["xgb"]["nb_none"],
                "xgb_nb": r["xgb"]["nb_model"], "lr_nb": r["lr"]["nb_model"],
                "xgb_minus_lr": r["xgb"]["nb_model"] - r["lr"]["nb_model"],
                "xgb_minus_lr_ci_low": ci["xgb_vs_lr"][0],
                "xgb_minus_lr_ci_high": ci["xgb_vs_lr"][1],
            })
            for mk in MODELS:
                out[f"{mk}_n_flagged"] = r[mk]["n_flagged"]
                out[f"{mk}_tp"], out[f"{mk}_fp"] = r[mk]["tp"], r[mk]["fp"]
                out[f"{mk}_nri_per_100_vs_all"] = r[mk]["net_reduction_in_interventions_per_100"]
            out.assign(
                cohort=cohort, cohort_label=COHORTS[cohort]["label"],
                cohort_n=COHORTS[cohort]["cohort_n"], outcome=outcome,
                event="non_adherence", orientation="flipped: y=1-y_true, p=1-y_pred_proba",
                n=n, prevalence_nonadherent=round(rho, 4),
            ).to_csv(OUT_CSV_DIR / f"v4_dca_{cohort}_{outcome}_curve.csv", index=False)

            single_panel(cohort, outcome, r, meta[(cohort, outcome)])

            for t in REPORT_TS:
                i = int(np.flatnonzero(GRID == t)[0])
                row = {
                    "cohort": cohort, "cohort_label": COHORTS[cohort]["label"],
                    "cohort_n": COHORTS[cohort]["cohort_n"], "outcome": outcome,
                    "event": "non_adherence",
                    "orientation": "flipped: y=1-y_true, p=1-y_pred_proba",
                    "n": n, "n_events": int(y.sum()), "prevalence_nonadherent": round(rho, 4),
                    "threshold": t, "nb_all": round(float(r["xgb"]["nb_all"][i]), 5) + 0.0,
                }
                for mk in MODELS:
                    flagged = int(r[mk]["n_flagged"][i])
                    # A rule that flags (almost) nobody IS treat-none, and one that flags
                    # everybody IS treat-all; their "advantage over treat-all" is not the
                    # model's doing and must not be quoted as such.
                    deg = flagged < DEGENERATE_FRAC * n or flagged > (1 - DEGENERATE_FRAC) * n
                    d_all = float(r[mk]["nb_model"][i] - r[mk]["nb_all"][i])
                    lo_a, hi_a = ci[f"{mk}_vs_all"][0][i], ci[f"{mk}_vs_all"][1][i]
                    lo_n, hi_n = ci[f"{mk}_vs_none"][0][i], ci[f"{mk}_vs_none"][1][i]
                    row |= {
                        f"{mk}_n_flagged": flagged,
                        f"{mk}_pct_flagged": round(100.0 * flagged / n, 2),
                        f"{mk}_degenerate": deg,
                        f"{mk}_tp": int(r[mk]["tp"][i]), f"{mk}_fp": int(r[mk]["fp"][i]),
                        f"{mk}_nb": round(float(r[mk]["nb_model"][i]), 5) + 0.0,
                        f"{mk}_minus_all": np.nan if deg else round(d_all, 5) + 0.0,
                        f"{mk}_minus_all_ci_low": np.nan if deg else round(float(lo_a), 5) + 0.0,
                        f"{mk}_minus_all_ci_high": np.nan if deg else round(float(hi_a), 5) + 0.0,
                        f"{mk}_minus_all_excludes_zero": (np.nan if deg
                                                          else bool(lo_a > 0 or hi_a < 0)),
                        f"{mk}_minus_none_ci_low": np.nan if deg else round(float(lo_n), 5) + 0.0,
                        f"{mk}_minus_none_ci_high": np.nan if deg else round(float(hi_n), 5) + 0.0,
                        f"{mk}_nri_per_100_vs_all":
                            np.nan if (deg or d_all < 0)
                            else round(float(r[mk]["net_reduction_in_interventions_per_100"][i]), 2),
                        f"{mk}_useful_span_margin_{MARGIN}": fmt_runs(useful[mk]),
                        f"{mk}_nb_below_zero_span": fmt_runs(harm[mk]),
                    }
                lo_d, hi_d = ci["xgb_vs_lr"][0][i], ci["xgb_vs_lr"][1][i]
                row |= {
                    "xgb_minus_lr": round(float(r["xgb"]["nb_model"][i]
                                                - r["lr"]["nb_model"][i]), 5) + 0.0,
                    "xgb_minus_lr_ci_low": round(float(lo_d), 5) + 0.0,
                    "xgb_minus_lr_ci_high": round(float(hi_d), 5) + 0.0,
                    "xgb_minus_lr_excludes_zero": bool(lo_d > 0 or hi_d < 0),
                    "xgb_wins_span": fmt_runs(xgb_wins),
                    "logreg_wins_span": fmt_runs(lr_wins),
                }
                summary_rows.append(row)

            print(f"{cohort}/{outcome:<8} prev={rho:.3f} | useful>={MARGIN}NB  "
                  f"XGB {fmt_runs(useful['xgb'])}   LR {fmt_runs(useful['lr'])}\n"
                  f"{'':>22}| XGB>LR (CI excl. 0) {fmt_runs(xgb_wins)}"
                  f"   LR>XGB {fmt_runs(lr_wins)}")

    grid_figure(curves, meta)
    gain_figure(curves, meta)
    head_to_head_figure(curves, meta, cis)
    pd.DataFrame(summary_rows).to_csv(OUT_CSV_DIR / "v4_dca_summary.csv", index=False)
    print(f"\nfigures -> {OUT_IMG_DIR}\ncurves + v4_dca_summary.csv -> {OUT_CSV_DIR}")


if __name__ == "__main__":
    main()
