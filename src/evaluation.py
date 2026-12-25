"""Evaluation helpers: prevalence CIs (Phase 1), thresholds, prior correction and the
bootstrap used for the final test-set comparison (Phase 3)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from tqdm.auto import tqdm

TARGET_RECALL = 0.80  # operating point "recall >= 0.80" (spec section 0)
N_BOOT = 1000


def wilson_ci(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion ``k / n``."""
    if n <= 0 or not 0 <= k <= n:
        raise ValueError(f"Need n > 0 and 0 <= k <= n, got k={k}, n={n}")
    z = norm.ppf(1 - alpha / 2)
    p = k / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return float(max(0.0, centre - half)), float(min(1.0, centre + half))


def weighted_prevalence(y: np.ndarray, w: np.ndarray) -> float:
    """Survey-weighted share of positives: sum(w * y) / sum(w)."""
    y_arr = np.asarray(y, dtype="float64")
    w_arr = np.asarray(w, dtype="float64")
    if y_arr.shape != w_arr.shape:
        raise ValueError(f"y and w must have the same shape, got {y_arr.shape} vs {w_arr.shape}")
    if np.isnan(y_arr).any() or np.isnan(w_arr).any():
        raise ValueError("y and w must not contain NaN; drop missing rows first")
    total = w_arr.sum()
    if total <= 0:
        raise ValueError("Sum of weights must be positive")
    return float((w_arr * y_arr).sum() / total)


def weighted_prevalence_ci(
    y: np.ndarray, w: np.ndarray, alpha: float = 0.05
) -> dict[str, float]:
    """Weighted prevalence with a normal-approximation CI based on Kish's effective n.

    ``n_eff = (sum w)^2 / sum w^2`` and ``se = sqrt(p (1 - p) / n_eff)``. This
    ignores strata/PSU design effects (not available in the public file), so
    the interval is approximate.
    """
    p = weighted_prevalence(y, w)
    w_arr = np.asarray(w, dtype="float64")
    n_eff = float(w_arr.sum() ** 2 / (w_arr**2).sum())
    half = float(norm.ppf(1 - alpha / 2) * np.sqrt(p * (1 - p) / n_eff))
    return {"p": p, "lo": max(0.0, p - half), "hi": min(1.0, p + half), "n_eff": n_eff}


def dummy_oof_predictions(
    strategy: str, y: np.ndarray, n_splits: int = 5, random_state: int = 42
) -> tuple[np.ndarray, np.ndarray]:
    """Out-of-fold hard predictions and scores of a ``DummyClassifier``.

    The classifier uses no features (constant ``X``). Predictions are derived
    from the same ``predict_proba`` draw as the scores, so both are consistent.
    Returns ``(y_pred, y_score)``.
    """
    y_arr = np.asarray(y).astype(int)
    X = np.zeros((len(y_arr), 1))
    model = DummyClassifier(strategy=strategy, random_state=random_state)
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    proba = cross_val_predict(model, X, y_arr, cv=cv, method="predict_proba")
    score = proba[:, 1]
    return (score >= 0.5).astype(int), score


def basic_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, y_score: np.ndarray | None = None
) -> dict[str, float]:
    """Threshold metrics, plus ROC-AUC and PR-AUC when ``y_score`` is given."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    out = {
        "accuracy": accuracy_score(y_true, y_pred),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "specificity": tn / (tn + fp) if (tn + fp) > 0 else float("nan"),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "mcc": matthews_corrcoef(y_true, y_pred),
    }
    if y_score is not None:
        out["roc_auc"] = roc_auc_score(y_true, y_score)
        out["pr_auc"] = average_precision_score(y_true, y_score)
    return {k: float(v) for k, v in out.items()}


# --------------------------------------------------------------------------- #
# Phase 3: operating thresholds (chosen on OOF train predictions only)
# --------------------------------------------------------------------------- #
def youden_threshold(y: np.ndarray, proba: np.ndarray) -> float:
    """Threshold maximising Youden's J = sensitivity + specificity - 1 on the given predictions."""
    fpr, tpr, thr = roc_curve(y, proba)
    return float(thr[np.argmax(tpr - fpr)])


def max_f1_threshold(y: np.ndarray, proba: np.ndarray) -> float:
    """Threshold maximising F1 on the given predictions."""
    prec, rec, thr = precision_recall_curve(y, proba)
    prec, rec = prec[:-1], rec[:-1]  # the last PR point has no threshold
    denom = prec + rec
    f1 = np.divide(2 * prec * rec, denom, out=np.zeros_like(denom), where=denom > 0)
    return float(thr[np.argmax(f1)])


def recall_threshold(y: np.ndarray, proba: np.ndarray, target: float = TARGET_RECALL) -> float:
    """Highest threshold whose recall is at least ``target`` (i.e. the most specific such rule)."""
    _, tpr, thr = roc_curve(y, proba)
    reached = np.flatnonzero(tpr >= target)
    if reached.size == 0:
        raise ValueError(f"Recall {target} is never reached")
    return float(thr[reached[0]])


def oof_thresholds(y: np.ndarray, proba: np.ndarray) -> dict[str, float]:
    """The three operating thresholds of the project: Youden J, max-F1 and recall >= 0.80."""
    return {
        "youden": youden_threshold(y, proba),
        "max_f1": max_f1_threshold(y, proba),
        "recall80": recall_threshold(y, proba),
    }


# --------------------------------------------------------------------------- #
# Phase 3: prior correction of class-weighted probabilities (Elkan 2001; Saerens et al. 2002)
# --------------------------------------------------------------------------- #
def effective_positive_share(prevalence: float, w_pos: float, w_neg: float = 1.0) -> float:
    """Positive share ``pi_s`` the learner effectively sees when positives get weight ``w_pos``.

    Weighting is equivalent to resampling, so ``pi_s = w_pos*pi / (w_pos*pi + w_neg*(1 - pi))``.
    ``class_weight="balanced"`` (``w_pos/w_neg = (1 - pi)/pi``) gives exactly 0.5; no weighting
    (``w_pos = w_neg``) gives ``pi`` itself.
    """
    if not 0 < prevalence < 1 or w_pos <= 0 or w_neg <= 0:
        raise ValueError(f"Need 0 < prevalence < 1 and positive weights, got {prevalence}, {w_pos}, {w_neg}")
    return float(w_pos * prevalence / (w_pos * prevalence + w_neg * (1 - prevalence)))


def prior_correct(proba: np.ndarray, prevalence: float, train_share: float) -> np.ndarray:
    """Map probabilities learnt at positive share ``pi_s`` back to the true prevalence ``pi``.

    ``p = p_s*(pi/pi_s) / (p_s*(pi/pi_s) + (1 - p_s)*((1 - pi)/(1 - pi_s)))``. The map is
    monotone, so ROC-AUC and PR-AUC are unchanged; only calibration (Brier) changes.
    """
    p_s = np.asarray(proba, dtype="float64")
    pos = p_s * (prevalence / train_share)
    neg = (1 - p_s) * ((1 - prevalence) / (1 - train_share))
    return pos / (pos + neg)


# --------------------------------------------------------------------------- #
# Phase 3: test-set summary and bootstrap
# --------------------------------------------------------------------------- #
def test_summary(y: np.ndarray, proba: np.ndarray, threshold: float, prevalence: float, train_share: float) -> dict[str, float]:
    """Ranking metrics, threshold metrics at ``threshold`` and raw / prior-corrected Brier score."""
    y = np.asarray(y).astype(int)
    out = basic_metrics(y, (proba >= threshold).astype(int), proba)
    out["brier"] = float(brier_score_loss(y, proba))
    out["brier_pc"] = float(brier_score_loss(y, prior_correct(proba, prevalence, train_share)))
    return out


def paired_bootstrap(y: np.ndarray, probas: dict[str, np.ndarray], n_boot: int = N_BOOT, seed: int = 42) -> pd.DataFrame:
    """ROC-AUC and PR-AUC of every model on the same ``n_boot`` resamples of the test set.

    Using identical resample indices for all models makes the differences between models paired.
    Returns a long frame with columns ``boot, model, roc_auc, pr_auc``.
    """
    y = np.asarray(y).astype(int)
    rng = np.random.default_rng(seed)
    rows: list[tuple] = []
    for b in tqdm(range(n_boot), desc="bootstrap resamples"):
        idx = rng.integers(0, len(y), len(y))
        yb = y[idx]
        for name, p in probas.items():
            pb = np.asarray(p)[idx]
            rows.append((b, name, roc_auc_score(yb, pb), average_precision_score(yb, pb)))
    return pd.DataFrame(rows, columns=["boot", "model", "roc_auc", "pr_auc"])


class SortedScores:
    """Scores pre-sorted once (descending), so bootstrap resamples need no re-sorting.

    A resample with replacement is equivalent to integer weights ``w = bincount(idx)`` on the
    original rows; ROC-AUC and PR-AUC are then weighted cumulative sums over the fixed order.
    ``last`` marks the end of each group of tied scores (one ROC/PR point per distinct score),
    which reproduces scikit-learn's tie handling exactly.
    """

    def __init__(self, y: np.ndarray, proba: np.ndarray):
        p = np.asarray(proba, dtype="float64")
        self.order = np.argsort(-p, kind="mergesort")
        ps = p[self.order]
        self.y = np.asarray(y, dtype="float64")[self.order]
        self.last = np.r_[ps[1:] != ps[:-1], True]

    def auc_ap(self, w: np.ndarray | None = None) -> tuple[float, float]:
        """Weighted ROC-AUC and PR-AUC (average precision); ``w`` is in original row order."""
        ws = np.ones_like(self.y) if w is None else np.asarray(w, dtype="float64")[self.order]
        tp = np.cumsum(ws * self.y)[self.last]
        fp = np.cumsum(ws * (1.0 - self.y))[self.last]
        n_pos, n_neg = tp[-1], fp[-1]
        if n_pos <= 0 or n_neg <= 0:
            raise ValueError("Both classes are needed for ROC-AUC / PR-AUC")
        auc = np.trapezoid(np.r_[0.0, tp / n_pos], np.r_[0.0, fp / n_neg])
        denom = tp + fp
        precision = np.divide(tp, denom, out=np.ones_like(tp), where=denom > 0)
        ap = np.sum(np.diff(np.r_[0.0, tp]) / n_pos * precision)
        return float(auc), float(ap)


def paired_bootstrap_fast(y: np.ndarray, probas: dict[str, np.ndarray], n_boot: int = N_BOOT,
                          seed: int = 42, desc: str = "bootstrap resamples") -> pd.DataFrame:
    """Same output and same resample indices as :func:`paired_bootstrap`, about 20x faster.

    Intended for large prediction vectors (pooled OOF predictions of the full training set).
    """
    y = np.asarray(y).astype(int)
    sorted_ = {name: SortedScores(y, p) for name, p in probas.items()}
    rng = np.random.default_rng(seed)
    rows: list[tuple] = []
    for b in tqdm(range(n_boot), desc=desc):
        w = np.bincount(rng.integers(0, len(y), len(y)), minlength=len(y))
        for name, s in sorted_.items():
            rows.append((b, name, *s.auc_ap(w)))
    return pd.DataFrame(rows, columns=["boot", "model", "roc_auc", "pr_auc"])


def cached_paired_bootstrap(path: Path, y: np.ndarray, probas: dict[str, np.ndarray], n_boot: int = N_BOOT,
                            seed: int = 42, fast: bool = False) -> tuple[pd.DataFrame, bool]:
    """:func:`paired_bootstrap` (or :func:`paired_bootstrap_fast`) cached to ``path``.

    The cache is reused only if the model names, test size, number of resamples, seed and a
    fingerprint of every probability vector (its sum) all match. Returns ``(boot, cached)``.
    """
    expected = {"models": sorted(probas), "n": int(len(y)), "n_boot": n_boot, "seed": seed,
                "fingerprint": {k: round(float(np.sum(p)), 3) for k, p in sorted(probas.items())}}
    meta = path.with_suffix(".json")
    if path.exists() and meta.exists() and json.loads(meta.read_text()) == expected:
        return pd.read_parquet(path), True
    boot = (paired_bootstrap_fast if fast else paired_bootstrap)(y, probas, n_boot, seed)
    boot.to_parquet(path)
    meta.write_text(json.dumps(expected, indent=2))
    return boot, False


def format_ci(point: float, lo: float, hi: float, digits: int = 3) -> str:
    """'0.853 [0.849, 0.857]'."""
    return f"{point:.{digits}f} [{lo:.{digits}f}, {hi:.{digits}f}]"


def percentile_ci(values: np.ndarray, alpha: float = 0.05) -> tuple[float, float]:
    """Percentile bootstrap interval."""
    lo, hi = np.percentile(np.asarray(values), [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def bootstrap_cis(boot: pd.DataFrame, metric: str) -> pd.DataFrame:
    """Per-model percentile 95% CI of ``metric`` from :func:`paired_bootstrap` (columns lo, hi)."""
    return boot.groupby("model")[metric].apply(lambda v: pd.Series(percentile_ci(v.to_numpy()), index=["lo", "hi"])).unstack()


def paired_delta(boot: pd.DataFrame, a: str, b: str, metric: str, point: float) -> dict[str, float]:
    """Paired bootstrap difference ``a - b`` of ``metric``: point estimate (full test set) and 95% CI."""
    wide = boot.pivot(index="boot", columns="model", values=metric)
    lo, hi = percentile_ci((wide[a] - wide[b]).to_numpy())
    return {"model": a, "reference": b, "metric": metric, "delta": float(point), "lo": lo, "hi": hi,
            "ci_excludes_0": bool(lo > 0 or hi < 0)}


def metric_vs_threshold(y: np.ndarray, proba: np.ndarray, thresholds: np.ndarray) -> pd.DataFrame:
    """Recall, precision, specificity, F1, balanced accuracy and accuracy over a threshold grid."""
    y = np.asarray(y).astype(int)
    rows = [{"threshold": float(t), **basic_metrics(y, (proba >= t).astype(int))} for t in thresholds]
    return pd.DataFrame(rows)


def select_model(summary: pd.DataFrame, boot: pd.DataFrame) -> tuple[str, pd.DataFrame]:
    """Selection rule (spec 6.8, paired-bootstrap version) on the test results.

    ``summary`` (index = model names as in ``boot``) needs ``pr_auc, brier_pc, complexity``.
    The model with the highest test PR-AUC is the candidate. It is compared with every simpler
    model (lower complexity rank, LR first) by the paired bootstrap ΔPR-AUC = candidate - simpler.
    If every 95% CI excludes 0, the candidate is kept. Otherwise the simplest model whose CI
    includes 0 is selected; equal complexity is broken by the lower prior-corrected Brier score.
    Returns ``(selected, annotated summary)`` sorted by complexity.
    """
    s = summary.sort_values(["complexity", "pr_auc"], ascending=[True, False]).copy()
    candidate = s["pr_auc"].idxmax()
    s[["delta_pr_auc", "delta_lo", "delta_hi"]] = np.nan
    s["indistinguishable"] = False
    for m in s.index[s["complexity"] < s.loc[candidate, "complexity"]]:
        d = paired_delta(boot, candidate, m, "pr_auc", s.loc[candidate, "pr_auc"] - s.loc[m, "pr_auc"])
        s.loc[m, ["delta_pr_auc", "delta_lo", "delta_hi"]] = [d["delta"], d["lo"], d["hi"]]
        s.loc[m, "indistinguishable"] = not d["ci_excludes_0"]
    tied = s[s["indistinguishable"]]
    selected = candidate if tied.empty else tied.sort_values(["complexity", "brier_pc"]).index[0]
    s["candidate"] = s.index == candidate
    s["selected"] = s.index == selected
    return str(selected), s
