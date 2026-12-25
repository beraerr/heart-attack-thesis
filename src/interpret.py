"""Phase 4 helpers: error analysis, SHAP interpretation, sensitivity refits, what-if analysis and
decision curves (PROJECT_SPEC.md, section 7).

The 2023 test set is read-only here (spec rule 1). Probabilities of the final model come from the
Phase 3 cache; every refit that Phase 4 is allowed to do is cached in ``models/p4_*``.
Thresholds are never chosen in this module: they are passed in (Phase 3, OOF train predictions).
"""
from __future__ import annotations

import hashlib
import json
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import shap
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from scipy.stats import kendalltau, spearmanr
from sklearn.calibration import calibration_curve
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from tqdm.auto import tqdm

from src import config, evaluation, modeling
from src.eda import AGE_LABELS

RS = config.RANDOM_STATE
QUADS: tuple[str, ...] = ("TP", "FP", "FN", "TN")
UNKNOWN = "Unknown"

# --------------------------------------------------------------------------- #
# Reverse-causality, compact-model, monotonic and classical-factor specifications
# --------------------------------------------------------------------------- #
# Treatment and consequence variables: measured *because of* (or after) an MI or its precursors.
REVERSE_CAUSALITY_DROP: tuple[str, ...] = (
    "bp_treated", "chol_status", "CHECKUP1", "GENHLTH", "PHYSHLTH", "poor_health_days",
    "any_functional_limitation", "DIFFWALK",
)
COMPACT_K = 10  # H7: pre-declared secondary model (<= 15 features)
COMPACT_SHAP_SAMPLE = 20_000
# Higher value = worse; the model must not predict a lower risk for a higher value.
MONOTONE_INCREASING: tuple[str, ...] = ("_AGEG5YR", "n_comorbidities", "GENHLTH", "smoking_intensity")
# Framingham-style risk factors (age, sex, smoking, diabetes, blood pressure, cholesterol).
CLASSICAL_FEATURES: tuple[str, ...] = ("_AGEG5YR", "is_female", "_SMOKER3", "diabetes_status", "bp_status", "chol_status")
# _SMOKER3: 1 = every day, 2 = some days, 3 = former, 4 = never -> intensity 3, 2, 1, 0.
SMOKING_INTENSITY_MAP: dict[float, float] = {4.0: 0.0, 3.0: 1.0, 2.0: 2.0, 1.0: 3.0}
SMOKING_LABELS: dict[float, str] = {4.0: "never", 3.0: "former", 2.0: "some days", 1.0: "every day"}

# --------------------------------------------------------------------------- #
# Subgroup definitions (audit columns are used here only, never as features)
# --------------------------------------------------------------------------- #
AGE_BAND_EDGES = [0, 5, 7, 9, 11, 13]  # _AGEG5YR codes: 1-5 = 18-44, 6-7 = 45-54, 8-9 = 55-64, 10-11 = 65-74, 12-13 = 75+
AGE_BAND_LABELS = ["18–44", "45–54", "55–64", "65–74", "75+"]
INCOME_MAP = {**{k: "<$25k" for k in (1, 2, 3, 4)}, **{k: "$25–50k" for k in (5, 6)},
              **{k: "$50–100k" for k in (7, 8)}, **{k: "≥$100k" for k in (9, 10, 11)}}
INCOME_ORDER = ["<$25k", "$25–50k", "$50–100k", "≥$100k"]
EDUCATION_MAP = {1: "< High school", 2: "< High school", 3: "< High school", 4: "High school",
                 5: "Some college", 6: "College graduate"}
EDUCATION_ORDER = ["< High school", "High school", "Some college", "College graduate"]
RACE_MAP = {1: "White", 2: "Black", 3: "AI/AN", 4: "Asian", 5: "NHOPI", 6: "Other", 7: "Multiracial", 8: "Hispanic"}
RACE_ORDER = list(RACE_MAP.values())
GENHLTH_MAP = {1: "Excellent", 2: "Very good", 3: "Good", 4: "Fair", 5: "Poor"}


def save_table(df: pd.DataFrame, name: str, index: bool = False) -> Path:
    """Write ``df`` to ``reports/tables/{name}.csv`` (spec rule 8) and return the path."""
    config.TAB_DIR.mkdir(parents=True, exist_ok=True)
    path = config.TAB_DIR / f"{name}.csv"
    df.to_csv(path, index=index)
    return path


def _categorical(labels: pd.Series, order: list[str]) -> pd.Series:
    """Ordered categorical of string ``labels``; NaN becomes ``UNKNOWN`` (kept last if present)."""
    out = labels.astype(object).where(labels.notna(), UNKNOWN)
    cats = [c for c in [*order, UNKNOWN] if (out == c).any()]
    unexpected = set(out.unique()) - set(cats)
    if unexpected:
        raise ValueError(f"Labels {sorted(unexpected)} are not in the declared order {order}")
    return pd.Series(pd.Categorical(out, categories=cats, ordered=True), index=labels.index)


def _mapped(values: pd.Series, mapping: dict, order: list[str]) -> pd.Series:
    return _categorical(values.map(mapping), order)


def age_band(age5: pd.Series) -> pd.Series:
    """Five age bands (18–44, 45–54, 55–64, 65–74, 75+) from ``_AGEG5YR``; NaN -> Unknown."""
    return _categorical(pd.cut(age5, bins=AGE_BAND_EDGES, labels=AGE_BAND_LABELS).astype(object), AGE_BAND_LABELS)


def audit_groups(df: pd.DataFrame) -> dict[str, pd.Series]:
    """The subgroup variables of the error and fairness analysis (spec 7.1), in display order."""
    return {
        "Age group": age_band(df["_AGEG5YR"]),
        "Sex": _mapped(df["is_female"], {0.0: "Male", 1.0: "Female"}, ["Male", "Female"]),
        "Income": _mapped(df["INCOME3"], INCOME_MAP, INCOME_ORDER),
        "Education": _mapped(df["EDUCA"], EDUCATION_MAP, EDUCATION_ORDER),
        "Urban/rural": _mapped(df["is_rural"], {0.0: "Urban", 1.0: "Rural"}, ["Urban", "Rural"]),
        "SDOH module": _mapped(df["sdoh_module"], {0: "Not asked", 1: "Asked"}, ["Not asked", "Asked"]),
        "Race/ethnicity (audit)": _mapped(df["_RACE"], RACE_MAP, RACE_ORDER),
    }


# --------------------------------------------------------------------------- #
# 1. Error analysis
# --------------------------------------------------------------------------- #
def quadrant(y: np.ndarray, pred: np.ndarray) -> pd.Series:
    """Confusion-matrix cell (TP, FP, FN, TN) of every row, as an ordered categorical."""
    y, pred = np.asarray(y).astype(int), np.asarray(pred).astype(int)
    q = np.select([(y == 1) & (pred == 1), (y == 0) & (pred == 1), (y == 1) & (pred == 0)], ["TP", "FP", "FN"], "TN")
    return pd.Series(pd.Categorical(q, categories=list(QUADS), ordered=True))


def confusion_row(y: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    """Counts and rates of one confusion matrix (rates are conditional on the true class / the prediction)."""
    q = quadrant(y, pred).value_counts()
    tp, fp, fn, tn = (int(q[c]) for c in QUADS)
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "tpr": tp / (tp + fn), "fnr": fn / (tp + fn),
            "tnr": tn / (tn + fp), "fpr": fp / (tn + fp), "ppv": tp / (tp + fp), "npv": tn / (tn + fn)}


def plot_confusion(ax: Axes, row: dict[str, float], title: str) -> None:
    """Confusion matrix with counts and row rates (share of each true class)."""
    mat = np.array([[row["tn"], row["fp"]], [row["fn"], row["tp"]]])
    rates = np.array([[row["tnr"], row["fpr"]], [row["fnr"], row["tpr"]]])
    ax.imshow(rates, cmap="Blues", vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{mat[i, j]:,}\n({100 * rates[i, j]:.1f}%)", ha="center", va="center",
                    color="white" if rates[i, j] > 0.5 else "black")
    ax.set_xticks([0, 1], ["no MI", "MI"])
    ax.set_yticks([0, 1], ["no MI", "MI"])
    ax.set_xlabel("predicted")
    ax.set_ylabel("observed")
    ax.set_title(title)
    ax.grid(False)
    ax.spines[:].set_visible(False)


def profile_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Categorical versions of the key features used in the TP / FP / FN / TN profiles."""
    comorb = df["n_comorbidities"].clip(upper=3).map({0.0: "0", 1.0: "1", 2.0: "2", 3.0: "3+"})
    return pd.DataFrame({
        "Age group": age_band(df["_AGEG5YR"]),
        "Sex": _mapped(df["is_female"], {0.0: "Male", 1.0: "Female"}, ["Male", "Female"]),
        "GENHLTH": _mapped(df["GENHLTH"], GENHLTH_MAP, list(GENHLTH_MAP.values())),
        "n_comorbidities": _categorical(comorb, ["0", "1", "2", "3+"]),
        "Stroke": _mapped(df["CVDSTRK3"], {0.0: "No", 1.0: "Yes"}, ["No", "Yes"]),
        "Diabetes": _mapped(df["diabetes_status"], {0.0: "No", 1.0: "Prediabetes", 2.0: "Diabetes"},
                            ["No", "Prediabetes", "Diabetes"]),
        "Blood pressure": _mapped(df["bp_status"], {0.0: "Normal", 1.0: "Borderline", 2.0: "Hypertension"},
                                  ["Normal", "Borderline", "Hypertension"]),
        "Cholesterol": _mapped(df["chol_status"], {0.0: "Normal", 1.0: "High, untreated", 2.0: "Medicated"},
                               ["Normal", "High, untreated", "Medicated"]),
        "Smoking": _mapped(df["_SMOKER3"], SMOKING_LABELS, ["never", "former", "some days", "every day"]),
        "Income": _mapped(df["INCOME3"], INCOME_MAP, INCOME_ORDER),
        "SDOH module": _mapped(df["sdoh_module"], {0: "Not asked", 1: "Asked"}, ["Not asked", "Asked"]),
    }, index=df.index)


def quadrant_profile(prof: pd.DataFrame, quad: pd.Series) -> pd.DataFrame:
    """Share (%) of every feature level within TP, FP, FN, TN and the difference (pp) to TP.

    ``prof`` and ``quad`` must be row-aligned (``quad`` carries a default RangeIndex).
    """
    q = quad.astype(str).to_numpy()
    rows = []
    for col in prof.columns:
        ct = pd.crosstab(prof[col].to_numpy(), q).reindex(columns=list(QUADS), fill_value=0)
        share = 100 * ct / ct.sum()
        for level in prof[col].cat.categories:
            if level not in share.index:
                continue
            row = {"feature": col, "level": str(level)}
            row.update({f"{c}_pct": float(share.loc[level, c]) for c in QUADS})
            row.update({f"d_{c}_vs_TP": float(share.loc[level, c] - share.loc[level, "TP"]) for c in ("FP", "FN", "TN")})
            rows.append(row)
    return pd.DataFrame(rows)


def subgroup_errors(y: np.ndarray, pred: np.ndarray, groups: dict[str, pd.Series]) -> pd.DataFrame:
    """FNR, FPR and PPV with Wilson 95% CIs for every level of every subgroup variable."""
    y, pred = np.asarray(y).astype(int), np.asarray(pred).astype(int)
    rows = []
    for var, g in groups.items():
        for level in g.cat.categories:
            m = (g == level).to_numpy()
            yy, pp = y[m], pred[m]
            n_pos, n_neg = int(yy.sum()), int((1 - yy).sum())
            fn, fp = int(((yy == 1) & (pp == 0)).sum()), int(((yy == 0) & (pp == 1)).sum())
            tp = n_pos - fn
            row = {"variable": var, "level": str(level), "n": int(m.sum()), "n_pos": n_pos,
                   "prevalence": n_pos / m.sum(), "fn": fn, "fp": fp}
            for name, k, n in (("fnr", fn, n_pos), ("fpr", fp, n_neg), ("ppv", tp, tp + fp)):
                lo, hi = evaluation.wilson_ci(k, n) if n > 0 else (np.nan, np.nan)
                row.update({name: k / n if n > 0 else np.nan, f"{name}_lo": lo, f"{name}_hi": hi})
            rows.append(row)
    return pd.DataFrame(rows)


def plot_subgroup_errors(tabs: dict[str, pd.DataFrame], overall: dict[str, dict[str, float]]) -> Figure:
    """FNR (left) and FPR (right) per subgroup level with Wilson CIs, one marker colour per threshold."""
    import matplotlib.pyplot as plt

    base = next(iter(tabs.values()))
    n = len(base)
    ypos = np.arange(n)[::-1].astype(float)
    labels = [f"{v.split(' (')[0]} · {lv}" for v, lv in zip(base["variable"], base["level"])]
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 0.2 * n + 1.3), sharey=True)
    offsets = np.linspace(-0.17, 0.17, len(tabs)) if len(tabs) > 1 else [0.0]
    for ax, rate, title in zip(axes, ("fnr", "fpr"), ("False-negative rate (1 − recall)", "False-positive rate")):
        for off, (name, t) in zip(offsets, tabs.items()):
            lo, hi = t[rate] - t[f"{rate}_lo"], t[f"{rate}_hi"] - t[rate]
            cont = ax.errorbar(t[rate], ypos + off, xerr=[lo, hi], fmt="o", ms=3, lw=1, capsize=1.5, label=name)
            ax.axvline(overall[name][rate], ls=":", lw=1, color=cont.lines[0].get_color())
        bounds = np.flatnonzero(base["variable"].to_numpy()[1:] != base["variable"].to_numpy()[:-1])
        for b in bounds:
            ax.axhline(ypos[b] - 0.5, color="0.8", lw=0.8)
        ax.set_title(title, fontsize=10)
        ax.set_xlim(0, 1)
    axes[0].set_yticks(ypos, labels, fontsize=8)
    axes[0].legend(loc="lower left", fontsize=8, frameon=True)
    fig.tight_layout()
    return fig


SUMMARY_FEATURES: dict[str, Callable[[pd.DataFrame], pd.Series]] = {
    "age group code (1 = 18–24 … 13 = 80+)": lambda d: d["_AGEG5YR"],
    "female (share)": lambda d: d["is_female"],
    "GENHLTH (1 = excellent … 5 = poor)": lambda d: d["GENHLTH"],
    "n_comorbidities": lambda d: d["n_comorbidities"],
    "stroke (share)": lambda d: d["CVDSTRK3"],
    "diabetes (share)": lambda d: (d["diabetes_status"] == 2).where(d["diabetes_status"].notna()),
    "hypertension (share)": lambda d: (d["bp_status"] == 2).where(d["bp_status"].notna()),
    "high cholesterol, told or treated (share)": lambda d: (d["chol_status"] > 0).where(d["chol_status"].notna()),
    "current smoker (share)": lambda d: d["_SMOKER3"].isin([1, 2]).where(d["_SMOKER3"].notna()),
    "income < $25k (share of known)": lambda d: (d["INCOME3"] <= 4).where(d["INCOME3"].notna()),
}


def hardest_errors(df: pd.DataFrame, score: pd.Series, quad: pd.Series, n: int = 20) -> pd.DataFrame:
    """Aggregate profile of the ``n`` false negatives with the lowest scores and the ``n`` false
    positives with the highest scores, next to all rows of the same error type. No row-level output."""
    quad = pd.Series(quad.astype(str).to_numpy(), index=df.index)
    rows = []
    for err, ascending in (("FN", True), ("FP", False)):
        in_err = quad == err
        ids = score[in_err].sort_values(ascending=ascending).head(n).index
        hard, whole = df.loc[ids], df[in_err]
        rows.append({"group": f"{err} (hardest {n})", "feature": "mean score", "hardest": float(score.loc[ids].mean()),
                     "all_of_type": float(score[in_err].mean())})
        for label, fn in SUMMARY_FEATURES.items():
            rows.append({"group": f"{err} (hardest {n})", "feature": label, "hardest": float(fn(hard).mean()),
                         "all_of_type": float(fn(whole).mean())})
    return pd.DataFrame(rows)


def calibration_by_group(y: np.ndarray, p: np.ndarray, groups: pd.Series, n_bins: int = 8,
                         min_pos: int = 30) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Reliability curves (quantile bins) and calibration-in-the-large per subgroup level.

    ``p`` are prior-corrected probabilities. Levels with fewer than ``min_pos`` positives get a
    summary row but no curve. Returns ``(curves, summary)``.
    """
    y, p = np.asarray(y).astype(int), np.asarray(p, dtype="float64")
    curves, summary = [], []
    for level in groups.cat.categories:
        m = (groups == level).to_numpy()
        yy, pp = y[m], p[m]
        summary.append({"level": str(level), "n": int(m.sum()), "n_pos": int(yy.sum()), "observed": float(yy.mean()),
                        "mean_predicted": float(pp.mean()), "obs_over_exp": float(yy.mean() / pp.mean()),
                        "brier": float(brier_score_loss(yy, pp))})
        if yy.sum() >= min_pos:
            frac, mean_pred = calibration_curve(yy, pp, n_bins=n_bins, strategy="quantile")
            curves.append(pd.DataFrame({"level": str(level), "mean_predicted": mean_pred, "observed": frac}))
    return pd.concat(curves, ignore_index=True), pd.DataFrame(summary)


# --------------------------------------------------------------------------- #
# 2a. SHAP (TreeExplainer on the final XGBoost, log-odds scale)
# --------------------------------------------------------------------------- #
@dataclass
class ShapResult:
    """SHAP values of a stratified test sample (log-odds of the class-weighted model)."""

    values: pd.DataFrame
    base_value: float
    X: pd.DataFrame
    y: np.ndarray
    proba: np.ndarray
    cached: bool


def cached_shap(path: Path, pipe, X: pd.DataFrame, y: np.ndarray, proba: np.ndarray, n: int = 10_000) -> ShapResult:
    """SHAP values on a stratified ``n``-row sample of ``X``; cached to ``path`` (parquet) + ``.json``.

    The parquet holds one SHAP column per feature plus ``base_value``, ``y`` and ``proba``. The
    additivity ``base + sum(SHAP) = margin`` is verified on the first 1,000 rows.
    """
    y = np.asarray(y).astype(int)
    pos, _ = train_test_split(np.arange(len(y)), train_size=n, stratify=y, random_state=RS)
    pos = np.sort(pos)
    sample_index = X.index[pos]
    expected = {"features": list(X.columns), "n": n, "n_rows": len(X), "n_pos_in_sample": int(y[pos].sum())}
    meta = path.with_suffix(".json")
    if path.exists() and meta.exists() and json.loads(meta.read_text()) == expected:
        cached = pd.read_parquet(path)
        if cached.index.equals(sample_index):
            return ShapResult(cached[list(X.columns)], float(cached["base_value"].iloc[0]), X.iloc[pos],
                              cached["y"].to_numpy(), cached["proba"].to_numpy(), True)
    clf = pipe.named_steps["clf"]
    explainer = shap.TreeExplainer(clf)
    Xs = X.iloc[pos]
    parts = [np.asarray(explainer.shap_values(Xs.iloc[c])) for c in tqdm(np.array_split(np.arange(len(Xs)), 10), desc="SHAP chunks")]
    values = np.vstack(parts)
    base = float(np.ravel(explainer.expected_value)[0])
    if values.shape != Xs.shape:
        raise ValueError(f"Unexpected SHAP output shape {values.shape}, expected {Xs.shape}")
    margin = clf.predict(Xs.iloc[:1000], output_margin=True)
    err = float(np.abs(base + values[:1000].sum(axis=1) - margin).max())
    if err > 1e-2:
        raise ValueError(f"SHAP additivity violated: max |base + sum(SHAP) - margin| = {err:.4g}")
    out = pd.DataFrame(values, columns=list(X.columns), index=sample_index)
    out["base_value"] = base
    out["y"] = y[pos]
    out["proba"] = np.asarray(proba)[pos]
    out.to_parquet(path)
    meta.write_text(json.dumps(expected, indent=2))
    return ShapResult(out[list(X.columns)], base, Xs, y[pos], np.asarray(proba)[pos], False)


def median_case(sr: ShapResult, mask: np.ndarray) -> int:
    """Position (within the SHAP sample) of the case at the median score among the rows of ``mask``."""
    ids = np.flatnonzero(mask)
    if ids.size == 0:
        raise ValueError("No case satisfies the selection mask")
    return int(ids[np.argsort(sr.proba[ids])][ids.size // 2])


def case_explanation(sr: ShapResult, i: int) -> shap.Explanation:
    """``shap.Explanation`` of the ``i``-th row of the SHAP sample (for waterfall plots)."""
    return shap.Explanation(values=sr.values.iloc[i].to_numpy(), base_values=sr.base_value,
                            data=sr.X.iloc[i].to_numpy(), feature_names=list(sr.X.columns))


def mean_abs_shap(values: pd.DataFrame) -> pd.Series:
    """Mean |SHAP| per feature, sorted descending."""
    return values.abs().mean().sort_values(ascending=False)


def cached_compact_ranking(path: Path, pipe, X_train: pd.DataFrame, y_train: np.ndarray, n: int = COMPACT_SHAP_SAMPLE) -> pd.Series:
    """Mean |SHAP| of the fitted final pipeline on a stratified ``n``-row sample of TRAIN (never test)."""
    from src import experiments

    meta = path.with_suffix(".json")
    expected = {"features": list(X_train.columns), "n": n, "n_train": len(X_train)}
    if path.exists() and meta.exists() and json.loads(meta.read_text()) == expected:
        return pd.read_parquet(path)["mean_abs_shap"]
    ranking = experiments.shap_ranking(pipe, X_train, np.asarray(y_train), n=n)
    ranking.rename("mean_abs_shap").to_frame().to_parquet(path)
    meta.write_text(json.dumps(expected, indent=2))
    return ranking


# --------------------------------------------------------------------------- #
# 2b. Ranking consistency (SHAP vs LR |log OR| vs mutual information)
# --------------------------------------------------------------------------- #
_LEVEL_SUFFIX = re.compile(r"^(.*)_(\d+(?:\.\d+)?)$")


def lr_logor_ranking(or_table: pd.DataFrame, features: list[str]) -> pd.Series:
    """Largest |log OR| (= |coef|, standardised inputs) per original feature, sorted descending.

    One-hot terms such as ``chol_status_2.0`` are mapped to their feature; missing-indicator terms are skipped.
    """
    best: dict[str, float] = {}
    for term, coef in zip(or_table["term"], or_table["coef"]):
        if term.startswith("missingindicator_"):
            continue
        match = _LEVEL_SUFFIX.match(term)
        base = term if term in features else (match.group(1) if match and match.group(1) in features else None)
        if base is None:
            raise ValueError(f"Cannot map logistic-regression term {term!r} to a model feature")
        best[base] = max(best.get(base, 0.0), abs(float(coef)))
    return pd.Series(best).sort_values(ascending=False)


def rank_consistency(rankings: dict[str, pd.Series], top: int = 10) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Spearman ρ, Kendall τ and top-``top`` overlap for every pair of importance rankings.

    Returns ``(ranks, pairs)``; ``ranks`` has one rank column per method (1 = most important).
    """
    ranks = pd.DataFrame({k: v.rank(ascending=False, method="average") for k, v in rankings.items()})
    names, rows = list(rankings), []
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            both = ranks[[a, b]].dropna()
            rho, _ = spearmanr(both[a], both[b])
            tau, _ = kendalltau(both[a], both[b])
            top_a, top_b = set(both[a].nsmallest(top).index), set(both[b].nsmallest(top).index)
            rows.append({"pair": f"{a} vs {b}", "n_features": len(both), "spearman_rho": float(rho),
                         "kendall_tau": float(tau), f"top{top}_overlap": len(top_a & top_b)})
    return ranks, pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# 2c. Refits (reverse causality, compact, monotonic, classical factors)
# --------------------------------------------------------------------------- #
def add_smoking_intensity(df: pd.DataFrame) -> pd.DataFrame:
    """Copy of ``df`` with ``smoking_intensity`` (never 0 < former 1 < some days 2 < every day 3).

    A fixed recode of ``_SMOKER3`` (no parameters are learnt), so it cannot leak.
    """
    out = df.copy()
    out["smoking_intensity"] = out["_SMOKER3"].map(SMOKING_INTENSITY_MAP).astype("float32")
    return out


# What-if grids: feature -> (values to set, tick labels). _SMOKER3 runs never -> every day.
WHATIF_GRIDS: dict[str, tuple[list[float], list[str]]] = {
    "_AGEG5YR": ([float(k) for k in AGE_LABELS], list(AGE_LABELS.values())),
    "_SMOKER3": ([4.0, 3.0, 2.0, 1.0], ["never", "former", "some days", "every day"]),
    "DRNKANY6": ([0.0, 1.0], ["no", "yes"]),
    "_RFBING6": ([0.0, 1.0], ["no", "yes"]),
    "GENHLTH": ([1.0, 2.0, 3.0, 4.0, 5.0], list(GENHLTH_MAP.values())),
    "n_comorbidities": ([float(k) for k in range(7)], [str(k) for k in range(7)]),
}


def constraint_vector(features: list[str], increasing: tuple[str, ...] = MONOTONE_INCREASING) -> tuple[int, ...]:
    """XGBoost ``monotone_constraints``: +1 for ``increasing`` features, 0 elsewhere."""
    missing = set(increasing) - set(features)
    if missing:
        raise ValueError(f"Constrained features {sorted(missing)} are not in the feature list")
    return tuple(1 if f in increasing else 0 for f in features)


def cached_refit(name: str, kind: str, features: list[str], train: pd.DataFrame, test: pd.DataFrame, params: dict,
                 monotone: bool = False) -> pd.Series:
    """Fit ``kind`` ('xgb' with tuned ``params`` or 'lr') on the full train set, predict the test set once.

    Class-weighted exactly as in Phase 3 (balanced), so raw probabilities live at pi_s = 0.5. The test
    probabilities are cached to ``models/p4_refit_{name}.parquet``; the cache is reused only if the
    features, parameters, constraints and row counts match. Returns a Series indexed like ``test``.
    """
    if kind not in ("xgb", "lr"):
        raise ValueError(f"kind must be 'xgb' or 'lr', got {kind!r}")
    path = config.MODEL_DIR / f"p4_refit_{name}.parquet"
    meta = path.with_suffix(".json")
    expected = {"kind": kind, "features": features, "params": hashlib.md5(json.dumps(params, sort_keys=True).encode()).hexdigest()[:10],
                "monotone": monotone, "n_train": len(train), "n_test": len(test)}
    if path.exists() and meta.exists() and json.loads(meta.read_text()).get("expected") == expected:
        cached = pd.read_parquet(path)["proba"]
        if cached.index.equals(test.index):
            return cached
    y_tr = train[config.TARGET].to_numpy().astype(int)
    t0 = time.perf_counter()
    if kind == "lr":
        pipe = modeling.build_pipeline("lr", features)
    else:
        p = {**params, **({"monotone_constraints": constraint_vector(features)} if monotone else {})}
        pipe = modeling.build_pipeline("xgb", features, p, modeling.balanced_pos_weight(y_tr))
    pipe.fit(train[features], y_tr)
    proba = pd.Series(pipe.predict_proba(test[features])[:, 1], index=test.index, name="proba")
    proba.to_frame().to_parquet(path)
    meta.write_text(json.dumps({"expected": expected, "fit_seconds": time.perf_counter() - t0}, indent=2))
    return proba


def auc_points(y: np.ndarray, probas: dict[str, np.ndarray]) -> pd.DataFrame:
    """Test ROC-AUC and PR-AUC of every named probability vector."""
    return pd.DataFrame({k: {"roc_auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p)}
                         for k, p in probas.items()}).T


def compare_variants(name: str, y: np.ndarray, full: np.ndarray, variants: dict[str, np.ndarray],
                     pairs: list[tuple[str, str]] | None = None) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Test ROC-AUC / PR-AUC with bootstrap CIs and paired deltas of ``variants`` against the final model.

    Uses the Phase 3 paired bootstrap (1,000 resamples, seed 42), cached to ``models/p4_boot_{name}.parquet``.
    ``full`` is the final model's raw test probability (named ``"full"``). ``pairs`` are ``(a, b)``
    delta pairs (a - b); the default is every variant against ``"full"``.
    Returns ``(cis, deltas, boot)``.
    """
    from src import experiments

    probas = {"full": np.asarray(full), **{k: np.asarray(v) for k, v in variants.items()}}
    boot, _ = evaluation.cached_paired_bootstrap(config.MODEL_DIR / f"p4_boot_{name}.parquet", y, probas, fast=True)
    points = auc_points(y, probas)
    cis = experiments.ci_table(boot, points)
    deltas = experiments.delta_table(boot, points, pairs or [(k, "full") for k in variants])
    deltas["relative_pct"] = [100 * d / points.loc[r, m] for d, r, m in zip(deltas["delta"], deltas["reference"], deltas["metric"])]
    return cis, deltas, boot


# --------------------------------------------------------------------------- #
# 2d. What-if analysis (partial dependence, ICE, population scenarios)
# --------------------------------------------------------------------------- #
def ice_curves(pipe, X: pd.DataFrame, feature: str, grid: list[float], prevalence: float, share: float) -> np.ndarray:
    """Prior-corrected predicted risk of every row of ``X`` with ``feature`` set to each grid value
    (n_rows x n_grid). The column mean is the partial dependence."""
    out = np.empty((len(X), len(grid)))
    for j, v in enumerate(grid):
        Xg = X.copy()
        Xg[feature] = np.float32(v)
        out[:, j] = evaluation.prior_correct(pipe.predict_proba(Xg)[:, 1], prevalence, share)
    return out


def population_whatif(pipe, X: pd.DataFrame, scenarios: dict[str, Callable[[pd.DataFrame], pd.DataFrame]],
                      prevalence: float, share: float) -> pd.DataFrame:
    """Mean change in prior-corrected predicted risk when every row is moved to a scenario.

    Reports the change over all rows (with a normal 95% CI of the mean) and among the rows the
    scenario actually modifies. These are model contrasts, not causal effects.
    """
    base = evaluation.prior_correct(pipe.predict_proba(X)[:, 1], prevalence, share)
    rows = []
    for name, fn in scenarios.items():
        Xn = fn(X.copy())
        new = evaluation.prior_correct(pipe.predict_proba(Xn)[:, 1], prevalence, share)
        delta = new - base
        changed = ~((Xn == X) | (Xn.isna() & X.isna())).all(axis=1).to_numpy()
        se = delta.std(ddof=1) / np.sqrt(len(delta))
        rows.append({"scenario": name, "mean_base_risk": base.mean(), "mean_new_risk": new.mean(),
                     "mean_change": delta.mean(), "ci_lo": delta.mean() - 1.96 * se, "ci_hi": delta.mean() + 1.96 * se,
                     "relative_change_pct": 100 * delta.mean() / base.mean(), "share_modified": changed.mean(),
                     "mean_change_among_modified": delta[changed].mean() if changed.any() else np.nan})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# 3. Age-stratified discrimination and decision curves
# --------------------------------------------------------------------------- #
def stratified_auc(y: np.ndarray, proba: np.ndarray, groups: pd.Series, n_boot: int = evaluation.N_BOOT,
                   seed: int = RS) -> pd.DataFrame:
    """ROC-AUC and PR-AUC within every level of ``groups`` with percentile bootstrap 95% CIs
    (resampling inside the level), plus size and prevalence."""
    y, proba = np.asarray(y).astype(int), np.asarray(proba, dtype="float64")
    rows = []
    for level in groups.cat.categories:
        if level == UNKNOWN:
            continue
        m = (groups == level).to_numpy()
        yy, pp = y[m], proba[m]
        s = evaluation.SortedScores(yy, pp)
        rng = np.random.default_rng(seed)
        boot = np.array([s.auc_ap(np.bincount(rng.integers(0, len(yy), len(yy)), minlength=len(yy)))
                         for _ in tqdm(range(n_boot), desc=f"bootstrap {level}", leave=False)])
        point = s.auc_ap()
        rows.append({"level": str(level), "n": int(m.sum()), "n_pos": int(yy.sum()), "prevalence": float(yy.mean()),
                     "roc_auc": point[0], "roc_auc_lo": np.percentile(boot[:, 0], 2.5), "roc_auc_hi": np.percentile(boot[:, 0], 97.5),
                     "pr_auc": point[1], "pr_auc_lo": np.percentile(boot[:, 1], 2.5), "pr_auc_hi": np.percentile(boot[:, 1], 97.5)})
    return pd.DataFrame(rows)


def decision_curve(y: np.ndarray, p: np.ndarray, thresholds: np.ndarray) -> pd.DataFrame:
    """Net benefit of the model (``p >= t``), of treating everyone and of treating no one.

    ``NB = TP/n - FP/n * t / (1 - t)``; ``p`` must be calibrated (prior-corrected) probabilities.
    """
    y, p = np.asarray(y).astype(int), np.asarray(p, dtype="float64")
    n, prev = len(y), float(y.mean())
    rows = []
    for t in thresholds:
        flag = p >= t
        tp, fp = int((flag & (y == 1)).sum()), int((flag & (y == 0)).sum())
        w = t / (1 - t)
        rows.append({"threshold": float(t), "nb_model": tp / n - fp / n * w, "nb_all": prev - (1 - prev) * w,
                     "nb_none": 0.0, "share_flagged": float(flag.mean())})
    return pd.DataFrame(rows)
