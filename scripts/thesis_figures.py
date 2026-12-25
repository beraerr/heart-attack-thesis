"""Rebuild thesis-ready versions of selected result figures.

Reads existing tables and caches only. Does not retrain models, recompute SHAP
or bootstraps, or overwrite files under ``reports/``. Saves PNG figures at
300 dpi to ``writing/figures/`` with the suffix ``_thesis``.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
from matplotlib.figure import Figure

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import config, experiments as ex, interpret as it, viz

OUT_DIR = ROOT / "writing" / "figures"
UNKNOWN = it.UNKNOWN
TIERS = ["DEMO", "CLINICAL", "SOCIAL", "COMBINED"]
MODELS = ["xgb", "lr"]
MODEL_LABEL = {"xgb": "XGBoost", "lr": "Logistic regression"}
THRESHOLDS = ("Youden J", "recall ≥ 0.80")
SHAP_MAX_DISPLAY = 15
ATOL = 1e-12
# p4_tab06 stores mean |SHAP| rounded to 8 decimal places.
SHAP_ATOL = 5e-9
# 14 cm thesis text width, in inches.
WIDTH_14CM = 14.0 / 2.54


def _require(path: Path) -> Path:
    """Return ``path`` if it exists; otherwise stop with a clear error."""
    if not path.is_file():
        raise FileNotFoundError(f"Required file is missing: {path}")
    return path


def save_thesis(fig: Figure, stem: str) -> Path:
    """Save ``fig`` as a 300 dpi PNG in ``writing/figures``."""
    if not stem or Path(stem).name != stem or Path(stem).suffix:
        raise ValueError(f"`stem` must be a bare file stem, got {stem!r}")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    png = OUT_DIR / f"{stem}.png"
    fig.savefig(png, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return png


def _close(actual: float, expected: float, what: str, atol: float = ATOL) -> None:
    """Fail if two plotted/source values differ beyond floating-point noise."""
    if not np.isclose(actual, expected, rtol=0.0, atol=atol, equal_nan=False):
        raise ValueError(f"{what}: plotted {actual!r} != source {expected!r}")


def load_shap_sample() -> tuple[pd.DataFrame, pd.DataFrame, float]:
    """Load cached SHAP values and the matching cleaned test-feature rows."""
    shap_path = _require(config.MODEL_DIR / "p4_shap.parquet")
    meta_path = _require(config.MODEL_DIR / "p4_shap.json")
    meta = json.loads(meta_path.read_text())
    features = list(meta["features"])
    cached = pd.read_parquet(shap_path)
    expected_cols = features + ["base_value", "y", "proba"]
    missing_cols = [c for c in expected_cols if c not in cached.columns]
    if missing_cols:
        raise ValueError(f"{shap_path.name} is missing columns: {missing_cols}")
    if cached.shape[0] != int(meta["n"]):
        raise ValueError(f"SHAP cache has {cached.shape[0]} rows, metadata n={meta['n']}")
    test_path = _require(config.DATA_PROCESSED / "test.parquet")
    X = pd.read_parquet(test_path, columns=features)
    missing_idx = cached.index.difference(X.index)
    if len(missing_idx):
        raise ValueError(f"{len(missing_idx)} SHAP sample rows are absent from the test set")
    X_sample = X.loc[cached.index, features]
    values = cached[features]
    base_value = float(cached["base_value"].iloc[0])
    return values, X_sample, base_value


def rebuild_shap_beeswarm() -> tuple[Path, dict[str, float]]:
    """Beeswarm of the cached SHAP sample with readable feature names."""
    values, X_sample, base_value = load_shap_sample()
    table = pd.read_csv(_require(config.TAB_DIR / "p4_tab06_shap_importance.csv"))
    if list(table["feature"]) != list(it.mean_abs_shap(values).index):
        raise ValueError("SHAP ranking from the cache does not match p4_tab06_shap_importance.csv")
    plotted: dict[str, float] = {}
    for _, row in table.iterrows():
        feat = str(row["feature"])
        mean_abs = float(values[feat].abs().mean())
        _close(mean_abs, float(row["mean_abs_shap"]), f"mean |SHAP| of {feat}", atol=SHAP_ATOL)
        plotted[feat] = mean_abs

    labels = [config.feature_label(c) for c in values.columns]
    explanation = shap.Explanation(
        values=values.to_numpy(),
        base_values=np.full(len(values), base_value),
        data=X_sample.to_numpy(),
        feature_names=labels,
    )
    shap.plots.beeswarm(explanation, max_display=SHAP_MAX_DISPLAY, show=False, plot_size=(7.4, 5.6))
    fig = plt.gcf()
    path = save_thesis(fig, "p4_fig06_shap_beeswarm_thesis")
    return path, plotted


def rebuild_subgroup_errors() -> tuple[Path, dict[str, float]]:
    """FNR/FPR by subgroup from the saved table, with the legend outside the axes."""
    sub = pd.read_csv(_require(config.TAB_DIR / "p4_tab03_subgroup_errors.csv"))
    cm = pd.read_csv(_require(config.TAB_DIR / "p4_tab01_confusion.csv")).set_index("threshold")
    tabs = {
        k: sub[(sub["threshold"] == k) & (sub["level"] != UNKNOWN)].reset_index(drop=True)
        for k in THRESHOLDS
    }
    overall = {k: {"fnr": float(cm.loc[k, "fnr"]), "fpr": float(cm.loc[k, "fpr"])} for k in THRESHOLDS}

    base = next(iter(tabs.values()))
    n = len(base)
    ypos = np.arange(n)[::-1].astype(float)
    labels = [f"{v.split(' (')[0]} · {lv}" for v, lv in zip(base["variable"], base["level"])]
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 0.2 * n + 1.6), sharey=True)
    offsets = np.linspace(-0.17, 0.17, len(tabs))
    plotted: dict[str, float] = {}
    handles = []
    legend_labels = []
    for ax, rate, title in zip(axes, ("fnr", "fpr"), ("False-negative rate (1 − recall)", "False-positive rate")):
        for off, (name, t) in zip(offsets, tabs.items()):
            lo = t[rate] - t[f"{rate}_lo"]
            hi = t[f"{rate}_hi"] - t[rate]
            cont = ax.errorbar(
                t[rate], ypos + off, xerr=[lo, hi], fmt="o", ms=3, lw=1, capsize=1.5, label=name
            )
            ax.axvline(overall[name][rate], ls=":", lw=1, color=cont.lines[0].get_color())
            if ax is axes[0]:
                handles.append(cont)
                legend_labels.append(name)
            for level, value, lo_v, hi_v in zip(t["level"], t[rate], t[f"{rate}_lo"], t[f"{rate}_hi"]):
                plotted[f"{name}|{level}|{rate}"] = float(value)
                plotted[f"{name}|{level}|{rate}_lo"] = float(lo_v)
                plotted[f"{name}|{level}|{rate}_hi"] = float(hi_v)
        bounds = np.flatnonzero(base["variable"].to_numpy()[1:] != base["variable"].to_numpy()[:-1])
        for b in bounds:
            ax.axhline(ypos[b] - 0.5, color="0.8", lw=0.8)
        ax.set_title(title, fontsize=10)
        ax.set_xlim(0, 1)
        plotted[f"overall|{rate}|Youden J"] = overall["Youden J"][rate]
        plotted[f"overall|{rate}|recall ≥ 0.80"] = overall["recall ≥ 0.80"][rate]
    axes[0].set_yticks(ypos, labels, fontsize=8)
    fig.legend(
        handles,
        legend_labels,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.02),
        ncol=2,
        fontsize=8,
        frameon=True,
    )
    fig.tight_layout()
    fig.subplots_adjust(bottom=0.08)
    path = save_thesis(fig, "p4_fig03_subgroup_errors_thesis")
    return path, plotted


def rebuild_tiers() -> tuple[Path, dict[str, float]]:
    """Tier comparison bars from the saved CI table, legend outside the axes."""
    tier_ci = pd.read_csv(_require(config.TAB_DIR / "p3b_tab04_tiers.csv"), index_col=0)
    prev_tab = pd.read_csv(_require(config.TAB_DIR / "p2_tab07_class_distribution.csv"))
    pi = float(prev_tab.loc[prev_tab["basis"] == "unweighted", "prev_pct"].iloc[0]) / 100.0

    palette = sns.color_palette("colorblind", 8)
    model_color = {"xgb": palette[0], "lr": palette[1]}
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3))
    x = np.arange(len(TIERS))
    plotted: dict[str, float] = {"prevalence": pi}
    handles = []
    legend_labels = []
    for ax, metric, title in [(axes[0], "pr_auc", "PR-AUC"), (axes[1], "roc_auc", "ROC-AUC")]:
        for i, m in enumerate(MODELS):
            rows_m = tier_ci.loc[[f"{m}_{t}" for t in TIERS]]
            err = np.vstack([rows_m[metric] - rows_m[f"{metric}_lo"], rows_m[f"{metric}_hi"] - rows_m[metric]])
            bars = ax.bar(
                x + (i - 0.5) * 0.38,
                rows_m[metric],
                0.38,
                yerr=err,
                capsize=3,
                color=model_color[m],
                label=MODEL_LABEL[m],
            )
            if ax is axes[0]:
                handles.append(bars)
                legend_labels.append(MODEL_LABEL[m])
            for tier, value, lo, hi in zip(TIERS, rows_m[metric], rows_m[f"{metric}_lo"], rows_m[f"{metric}_hi"]):
                plotted[f"{m}_{tier}|{metric}"] = float(value)
                plotted[f"{m}_{tier}|{metric}_lo"] = float(lo)
                plotted[f"{m}_{tier}|{metric}_hi"] = float(hi)
        ax.set_xticks(x, TIERS)
        ax.set(title=title, ylabel=title)
        if metric == "pr_auc":
            line = ax.axhline(pi, color="grey", lw=0.8, ls=":", label="prevalence")
            handles.append(line)
            legend_labels.append("prevalence")
        else:
            ax.set_ylim(0.5, 0.9)
    fig.legend(
        handles,
        legend_labels,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.02),
        ncol=3,
        fontsize=9,
        frameon=True,
    )
    fig.tight_layout()
    fig.subplots_adjust(bottom=0.16)
    path = save_thesis(fig, "p3b_fig05_tiers_thesis")
    return path, plotted


def rebuild_feature_count() -> tuple[Path, dict[str, float]]:
    """Feature-count curves with fonts large enough at a 14 cm display width."""
    abl = pd.read_csv(_require(config.TAB_DIR / "p3b_tab08_feature_count.csv"), index_col=0)
    abl = abl.sort_values("k")
    meets = abl[abl["pr_share_of_full"] >= ex.COMPACT_SHARE]
    if meets.empty:
        raise ValueError("No k in p3b_tab08_feature_count.csv reaches the compact-model share")
    compact_k = int(meets["k"].min())
    full_pr = float(abl.loc["k_all", "pr_auc"])
    share_line = float(ex.COMPACT_SHARE * full_pr)

    palette = sns.color_palette("colorblind", 8)
    # Two stacked panels keep every k tick readable at a 14 cm text width.
    fig, axes = plt.subplots(2, 1, figsize=(WIDTH_14CM, WIDTH_14CM * 1.05), sharex=True)
    plotted: dict[str, float] = {
        "compact_k": float(compact_k),
        "share_line": share_line,
        "full_pr_auc": full_pr,
    }
    handles = []
    legend_labels = []
    for ax, metric, title in [(axes[0], "pr_auc", "PR-AUC"), (axes[1], "roc_auc", "ROC-AUC")]:
        err = np.vstack([abl[metric] - abl[f"{metric}_lo"], abl[f"{metric}_hi"] - abl[metric]])
        line = ax.errorbar(
            abl["k"],
            abl[metric],
            yerr=err,
            marker="o",
            ms=6,
            capsize=3,
            color=palette[0],
            label="XGBoost (top-k by SHAP)",
        )
        if ax is axes[0]:
            handles.append(line)
            legend_labels.append("XGBoost (top-k by SHAP)")
        if metric == "pr_auc":
            h95 = ax.axhline(share_line, color=palette[3], ls="--", lw=1.4, label="95% of full model")
            hk = ax.axvline(compact_k, color="grey", ls=":", lw=1.4, label=f"compact model (k = {compact_k})")
            handles.extend([h95, hk])
            legend_labels.extend(["95% of full model", f"compact model (k = {compact_k})"])
        ax.set_ylabel(title, fontsize=13)
        ax.set_title(title, fontsize=13)
        ax.set_xticks(abl["k"].tolist())
        ax.tick_params(axis="both", labelsize=12)
        for k, value, lo, hi in zip(abl["k"], abl[metric], abl[f"{metric}_lo"], abl[f"{metric}_hi"]):
            plotted[f"k={int(k)}|{metric}"] = float(value)
            plotted[f"k={int(k)}|{metric}_lo"] = float(lo)
            plotted[f"k={int(k)}|{metric}_hi"] = float(hi)
    axes[1].set_xlabel("Number of features k", fontsize=13)
    fig.legend(
        handles,
        legend_labels,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.02),
        ncol=3,
        fontsize=11,
        frameon=True,
    )
    fig.tight_layout()
    fig.subplots_adjust(bottom=0.14)
    path = save_thesis(fig, "p3b_fig07_feature_count_thesis")
    return path, plotted


def check_subgroup(plotted: dict[str, float]) -> None:
    """Compare subgroup plot values with the source tables."""
    sub = pd.read_csv(_require(config.TAB_DIR / "p4_tab03_subgroup_errors.csv"))
    cm = pd.read_csv(_require(config.TAB_DIR / "p4_tab01_confusion.csv")).set_index("threshold")
    n_ok = 0
    for _, row in sub.iterrows():
        if row["level"] == UNKNOWN:
            continue
        for rate in ("fnr", "fpr"):
            for suffix in ("", "_lo", "_hi"):
                key = f"{row['threshold']}|{row['level']}|{rate}{suffix}"
                _close(plotted[key], float(row[f"{rate}{suffix}"]), key)
                n_ok += 1
    for thr in THRESHOLDS:
        for rate in ("fnr", "fpr"):
            key = f"overall|{rate}|{thr}"
            _close(plotted[key], float(cm.loc[thr, rate]), key)
            n_ok += 1
    print(f"p4_fig03_subgroup_errors: {n_ok} plotted values match the source tables")


def check_shap(plotted: dict[str, float]) -> None:
    """Compare beeswarm mean |SHAP| values with the importance table."""
    table = pd.read_csv(_require(config.TAB_DIR / "p4_tab06_shap_importance.csv"))
    n_ok = 0
    for _, row in table.iterrows():
        feat = str(row["feature"])
        _close(plotted[feat], float(row["mean_abs_shap"]), f"mean |SHAP| {feat}", atol=SHAP_ATOL)
        n_ok += 1
    top = list(table["feature"].head(SHAP_MAX_DISPLAY))
    print(
        f"p4_fig06_shap_beeswarm: {n_ok} mean |SHAP| values match p4_tab06; "
        f"top {SHAP_MAX_DISPLAY}: {', '.join(config.feature_label(f) for f in top)}"
    )


def check_tiers(plotted: dict[str, float]) -> None:
    """Compare tier bar heights and CIs with the source table."""
    tier_ci = pd.read_csv(_require(config.TAB_DIR / "p3b_tab04_tiers.csv"), index_col=0)
    prev_tab = pd.read_csv(_require(config.TAB_DIR / "p2_tab07_class_distribution.csv"))
    pi = float(prev_tab.loc[prev_tab["basis"] == "unweighted", "prev_pct"].iloc[0]) / 100.0
    _close(plotted["prevalence"], pi, "prevalence")
    n_ok = 1
    for m in MODELS:
        for tier in TIERS:
            key = f"{m}_{tier}"
            for metric in ("pr_auc", "roc_auc"):
                for suffix in ("", "_lo", "_hi"):
                    plotted_key = f"{key}|{metric}{suffix}"
                    _close(plotted[plotted_key], float(tier_ci.loc[key, f"{metric}{suffix}"]), plotted_key)
                    n_ok += 1
    print(f"p3b_fig05_tiers: {n_ok} plotted values match the source tables")


def check_feature_count(plotted: dict[str, float]) -> None:
    """Compare feature-count curve values with the source table."""
    abl = pd.read_csv(_require(config.TAB_DIR / "p3b_tab08_feature_count.csv"), index_col=0)
    n_ok = 0
    for idx, row in abl.iterrows():
        k = int(row["k"])
        for metric in ("pr_auc", "roc_auc"):
            for suffix in ("", "_lo", "_hi"):
                key = f"k={k}|{metric}{suffix}"
                _close(plotted[key], float(row[f"{metric}{suffix}"]), key)
                n_ok += 1
    meets = abl[abl["pr_share_of_full"] >= ex.COMPACT_SHARE]
    compact_k = int(meets["k"].min())
    _close(plotted["compact_k"], float(compact_k), "compact_k")
    _close(plotted["full_pr_auc"], float(abl.loc["k_all", "pr_auc"]), "full_pr_auc")
    _close(
        plotted["share_line"],
        float(ex.COMPACT_SHARE * abl.loc["k_all", "pr_auc"]),
        "share_line",
    )
    n_ok += 3
    print(f"p3b_fig07_feature_count: {n_ok} plotted values match the source tables")


def main() -> None:
    """Rebuild the four thesis figures and check them against the source tables."""
    viz.set_style()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    rebuilt: list[str] = []
    path, shap_vals = rebuild_shap_beeswarm()
    check_shap(shap_vals)
    rebuilt.append(path.name)

    path, sub_vals = rebuild_subgroup_errors()
    check_subgroup(sub_vals)
    rebuilt.append(path.name)

    path, tier_vals = rebuild_tiers()
    check_tiers(tier_vals)
    rebuilt.append(path.name)

    path, k_vals = rebuild_feature_count()
    check_feature_count(k_vals)
    rebuilt.append(path.name)

    print("files rebuilt:")
    for name in rebuilt:
        print(f"  {name}")


if __name__ == "__main__":
    main()
