"""Descriptive-analysis helpers for Phase 2 (all functions are applied to the training set only)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.metrics import mutual_info_score

from src import config
from src.evaluation import weighted_prevalence, wilson_ci

AGE_LABELS: dict[int, str] = {
    1: "18-24", 2: "25-29", 3: "30-34", 4: "35-39", 5: "40-44", 6: "45-49", 7: "50-54",
    8: "55-59", 9: "60-64", 10: "65-69", 11: "70-74", 12: "75-79", 13: "80+",
}
INCOME_LABELS: dict[int, str] = {
    1: "<10k", 2: "10-15k", 3: "15-20k", 4: "20-25k", 5: "25-35k", 6: "35-50k",
    7: "50-75k", 8: "75-100k", 9: "100-150k", 10: "150-200k", 11: "200k+",
}
EDUCA_LABELS: dict[int, str] = {
    1: "None/K", 2: "Grades 1-8", 3: "Grades 9-11", 4: "HS grad/GED",
    5: "Some college", 6: "College grad",
}
MAX_LEVELS_DISCRETE = 20  # features with more distinct values are binned


def feature_type(name: str) -> str:
    """vtype ('binary' | 'ordinal' | 'nominal' | 'numeric') of a cleaned feature name."""
    if name in config.DERIVED_BY_NAME:
        return config.DERIVED_BY_NAME[name].vtype
    return config.CATALOGUE_BY_NAME[name].vtype


def feature_tier(name: str) -> str:
    """Tier ('DEMO' | 'CLINICAL' | 'SOCIAL') of a cleaned feature name."""
    spec = config.DERIVED_BY_NAME.get(name) or config.CATALOGUE_BY_NAME[name]
    if spec.tier is None:
        raise ValueError(f"{name} is not a feature")
    return spec.tier


def prevalence_by(df: pd.DataFrame, col: str) -> pd.DataFrame:
    """MI prevalence (%) with Wilson 95% CI for each observed level of ``col`` (NaN excluded)."""
    rows = []
    for level, g in df.dropna(subset=[col]).groupby(col, observed=True):
        k, n = int(g[config.TARGET].sum()), len(g)
        lo, hi = wilson_ci(k, n)
        rows.append({"level": level, "n": n, "n_pos": k, "prev": 100 * k / n, "lo": 100 * lo, "hi": 100 * hi})
    return pd.DataFrame(rows)


def prevalence_by_two(df: pd.DataFrame, col: str, by: str) -> pd.DataFrame:
    """:func:`prevalence_by` for every level of a second variable ``by`` (column ``group``)."""
    parts = []
    for group, g in df.dropna(subset=[by]).groupby(by):
        t = prevalence_by(g, col)
        t.insert(0, "group", group)
        parts.append(t)
    return pd.concat(parts, ignore_index=True)


def _smd_numeric(a: pd.Series, b: pd.Series) -> float:
    """Standardised mean difference of two samples (NaN ignored)."""
    a, b = a.dropna(), b.dropna()
    pooled = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
    return float((a.mean() - b.mean()) / pooled) if pooled > 0 else 0.0


def smd_table(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """SMD (positives minus negatives) per feature; nominal: signed SMD of the level with the largest |SMD|."""
    pos = df[config.TARGET] == 1
    rows = []
    for c in cols:
        if feature_type(c) == "nominal":
            levels = sorted(df[c].dropna().unique())
            best = max(
                ((lv, _smd_numeric((df.loc[pos, c] == lv).astype(float), (df.loc[~pos, c] == lv).astype(float)))
                 for lv in levels),
                key=lambda t: abs(t[1]),
            )
            rows.append({"feature": c, "tier": feature_tier(c), "smd": best[1], "detail": f"level {best[0]:g}"})
        else:
            rows.append({"feature": c, "tier": feature_tier(c), "smd": _smd_numeric(df.loc[pos, c], df.loc[~pos, c]),
                         "detail": ""})
    out = pd.DataFrame(rows)
    return out.reindex(out["smd"].abs().sort_values(ascending=False).index).reset_index(drop=True)


def prevalence_ratios(df: pd.DataFrame, binary_cols: list[str], alpha: float = 0.05) -> pd.DataFrame:
    """Crude prevalence ratio (exposed vs. unexposed) of the target with Katz log-scale 95% CI.

    ``exposed`` is the value 1 (1 = condition present / risk present for every cleaned binary
    feature). Rows where the feature is missing are excluded.
    """
    z = norm.ppf(1 - alpha / 2)
    rows = []
    for c in binary_cols:
        d = df[[c, config.TARGET]].dropna()
        e, u = d[d[c] == 1][config.TARGET], d[d[c] == 0][config.TARGET]
        a, n1, cc, n0 = e.sum(), len(e), u.sum(), len(u)
        pr = (a / n1) / (cc / n0)
        se = np.sqrt(1 / a - 1 / n1 + 1 / cc - 1 / n0)
        rows.append(
            {"feature": c, "n_exposed": n1, "prev_exposed_pct": 100 * a / n1, "prev_unexposed_pct": 100 * cc / n0,
             "pr": pr, "lo": float(np.exp(np.log(pr) - z * se)), "hi": float(np.exp(np.log(pr) + z * se))}
        )
    return pd.DataFrame(rows).sort_values("pr", ascending=False).reset_index(drop=True)


def _codes(s: pd.Series, n_bins: int = 10) -> pd.Series:
    """Integer codes of a feature for discrete statistics: few levels kept, many levels quantile-binned.

    NaN stays NaN (callers decide whether it is its own category).
    """
    if s.nunique(dropna=True) <= MAX_LEVELS_DISCRETE:
        return s
    return pd.qcut(s, n_bins, duplicates="drop", labels=False)


def mutual_information(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Mutual information (bits) between each feature and the target.

    Plug-in estimate on the discretised feature; a missing value is its own category (-1), so
    informative missingness contributes. Features with more than 20 distinct values are binned
    into deciles.
    """
    y = df[config.TARGET].to_numpy().astype(int)
    rows = []
    for c in cols:
        x = _codes(df[c]).fillna(-1).to_numpy()
        rows.append({"feature": c, "tier": feature_tier(c), "mi_bits": mutual_info_score(y, x) / np.log(2)})
    return pd.DataFrame(rows).sort_values("mi_bits", ascending=False).reset_index(drop=True)


def cramers_v(x: pd.Series, y: pd.Series) -> float:
    """Bias-corrected Cramer's V (Bergsma 2013) on pairwise-complete observations."""
    d = pd.concat([x, y], axis=1).dropna()
    if d.empty:
        return float("nan")
    tab = pd.crosstab(d.iloc[:, 0], d.iloc[:, 1]).to_numpy().astype("float64")
    n = tab.sum()
    if min(tab.shape) < 2 or n < 2:
        return 0.0
    expected = np.outer(tab.sum(1), tab.sum(0)) / n
    phi2 = ((tab - expected) ** 2 / expected).sum() / n
    r, k = tab.shape
    phi2c = max(0.0, phi2 - (r - 1) * (k - 1) / (n - 1))
    rc, kc = r - (r - 1) ** 2 / (n - 1), k - (k - 1) ** 2 / (n - 1)
    denom = min(kc - 1, rc - 1)
    return float(np.sqrt(phi2c / denom)) if denom > 0 else 0.0


def association_matrix(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Absolute pairwise association: |Spearman| for non-nominal pairs, Cramer's V if one is nominal."""
    nominal = [c for c in cols if feature_type(c) == "nominal"]
    plain = [c for c in cols if c not in nominal]
    mat = pd.DataFrame(np.nan, index=cols, columns=cols)
    mat.loc[plain, plain] = df[plain].corr(method="spearman").abs().to_numpy()
    codes = {c: _codes(df[c]) for c in cols}
    for i, a in enumerate(cols):
        for b in cols[i + 1:]:
            if a in nominal or b in nominal:
                mat.loc[a, b] = mat.loc[b, a] = cramers_v(codes[a], codes[b])
    arr = mat.to_numpy(copy=True)
    np.fill_diagonal(arr, 1.0)
    return pd.DataFrame(arr, index=cols, columns=cols)


def _psi_bins(ref: pd.Series) -> tuple[str, np.ndarray]:
    """Binning rule derived from the reference sample only."""
    values = np.sort(ref.dropna().unique())
    if len(values) <= MAX_LEVELS_DISCRETE:
        return "discrete", values
    edges = np.unique(ref.dropna().quantile(np.linspace(0, 1, 11)).to_numpy())
    return "edges", edges


def _psi_codes(s: pd.Series, kind: str, ref_bins: np.ndarray) -> np.ndarray:
    """Bin index per value: NaN -> last bin, unseen discrete value -> second-to-last bin."""
    n_regular = len(ref_bins) if kind == "discrete" else len(ref_bins) - 1
    other, nan_bin = n_regular, n_regular + 1
    x = s.to_numpy(dtype="float64")
    if kind == "discrete":
        idx = np.searchsorted(ref_bins, x)
        idx_clip = np.clip(idx, 0, len(ref_bins) - 1)
        codes = np.where(ref_bins[idx_clip] == x, idx_clip, other)
    else:
        codes = np.clip(np.searchsorted(ref_bins[1:-1], x, side="right"), 0, n_regular - 1)
    return np.where(np.isnan(x), nan_bin, codes)


def psi(ref: pd.Series, new: pd.Series, eps: float = 1e-4) -> float:
    """Population Stability Index of ``new`` against ``ref`` (bins from ``ref`` only; NaN is a bin)."""
    kind, bins = _psi_bins(ref)
    n_regular = len(bins) if kind == "discrete" else len(bins) - 1
    size = n_regular + 2
    p_ref = np.bincount(_psi_codes(ref, kind, bins), minlength=size) / len(ref)
    p_new = np.bincount(_psi_codes(new, kind, bins), minlength=size) / len(new)
    p_ref, p_new = np.maximum(p_ref, eps), np.maximum(p_new, eps)
    return float(((p_new - p_ref) * np.log(p_new / p_ref)).sum())


def psi_table(ref: pd.DataFrame, new: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """PSI of every feature in ``cols`` (reference frame vs. new frame), sorted descending."""
    out = pd.DataFrame({"feature": cols, "psi": [psi(ref[c], new[c]) for c in cols]})
    out["tier"] = [feature_tier(c) for c in cols]
    return out.sort_values("psi", ascending=False).reset_index(drop=True)


def state_prevalence(df: pd.DataFrame) -> pd.DataFrame:
    """Per state: n, unweighted and survey-weighted MI prevalence (%), postal abbreviation."""
    rows = []
    for state, g in df.groupby(config.STATE_COL):
        rows.append(
            {
                "state_fips": int(state),
                "state": config.STATE_ABBR.get(int(state), str(int(state))),
                "n": len(g),
                "prev_unweighted_pct": 100 * g[config.TARGET].mean(),
                "prev_weighted_pct": 100 * weighted_prevalence(g[config.TARGET].to_numpy(), g[config.WEIGHT].to_numpy()),
            }
        )
    return pd.DataFrame(rows).sort_values("prev_weighted_pct", ascending=False).reset_index(drop=True)
