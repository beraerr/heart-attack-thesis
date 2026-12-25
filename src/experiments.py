"""Phase 3B experiment helpers (RQ1-RQ3, H1-H7).

Everything here runs on the 2023 training set with the project's 5-fold split
(:func:`src.modeling.cv_splitter`), except the temporal validation (RQ3) and the
labelled "what not to do" demo. Resampling (undersampling, SMOTE, stratified
subsampling) always sits inside an ``imblearn`` pipeline, so it only touches the
training part of a fold. Every result is cached in ``models/p3b_*``.
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import joblib
import numpy as np
import pandas as pd
import shap
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.under_sampling import RandomUnderSampler
from joblib import Parallel, delayed
from sklearn.base import BaseEstimator
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from tqdm.auto import tqdm

from src import config, evaluation, modeling
from src import features as feature_utils

RS = config.RANDOM_STATE
SHARES: tuple[float, ...] = (0.10, 0.20, 1 / 3, 0.50)  # target training positive shares
RESAMPLING_METHODS: tuple[str, ...] = ("rus", "smote", "weight", "control")
METHOD_LABEL: dict[str, str] = {
    "natural": "natural (no rebalancing)",
    "rus": "random undersampling",
    "smote": "SMOTE",
    "weight": "class weights",
    "control": "control: same n as RUS, natural share",
}
LR_FOLD_JOBS = 3  # LR (lbfgs) is single-threaded, so its folds run in parallel; 3 keeps RAM in check
SHAP_SAMPLE = 20_000
ABLATION_KS: tuple[int, ...] = (5, 10, 15, 20, 30)  # plus "all"
COMPACT_SHARE = 0.95  # H7: compact model must keep >= 95% of the full PR-AUC
H2_MIN_GAIN = 0.02
H4_MAX_ROC_CHANGE = 0.01
H6_MAX_ROC_DROP = 0.02
# Leave-one-group-out: display label -> catalogue ``group``. DEMO (age, sex) and biometrics
# (BMI) are not dropped; they stay in every reduced model.
LOGO_GROUPS: dict[str, str] = {
    "Health status": "health_status",
    "Comorbidities": "comorbidity",
    "Functional limitations": "functional",
    "Lifestyle": "lifestyle",
    "Socioeconomic": "ses",
    "Healthcare access": "access",
    "SDOH": "sdoh",
}


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #
def xgb_params() -> dict:
    """Tuned XGBoost hyperparameters from Phase 3A (``models/p3_params_xgb.json``)."""
    path = modeling.params_path("xgb")
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run the Phase 3A tuning first")
    return json.loads(path.read_text())["params"]


def params_hash(params: dict | None) -> str:
    """Short, stable fingerprint of a parameter dict (used in cache metadata)."""
    return hashlib.md5(json.dumps(params, sort_keys=True).encode()).hexdigest()[:10]


def fold_ids(y: np.ndarray) -> np.ndarray:
    """Fold number (0-4) of every row under :func:`modeling.cv_splitter` (depends on y only)."""
    y = np.asarray(y).astype(int)
    folds = np.full(len(y), -1, dtype="int8")
    for k, (_, va) in enumerate(modeling.cv_splitter().split(np.zeros(len(y)), y)):
        folds[va] = k
    return folds


def feature_group(name: str) -> str:
    """Catalogue ``group`` of a model feature. A derived feature must share the group of all its inputs."""
    if name in config.DERIVED_BY_NAME:
        d = config.DERIVED_BY_NAME[name]
        source_groups = {config.CATALOGUE_BY_NAME[s].group for s in d.sources}
        if source_groups != {d.group}:
            raise ValueError(f"Derived feature {name} (group {d.group}) has inputs from groups {source_groups}")
        return d.group
    return config.CATALOGUE_BY_NAME[name].group


def sdoh_features(features: list[str]) -> list[str]:
    """The SDOH-module items among ``features``."""
    return [f for f in features if feature_group(f) == "sdoh"]


def common_features() -> list[str]:
    """COMMON tier (spec section 0): COMBINED features usable in both years, model-ready names.

    Uses the Phase 1 availability table (column presence and % missing per year only).
    """
    avail = pd.read_csv(config.TAB_DIR / "p1_tab01_availability.csv")
    kept_raw, _ = feature_utils.common_features(avail)
    return config.model_features("COMBINED", available_raw=set(kept_raw))


def weight_for_share(y: np.ndarray, share: float) -> float:
    """Positive-class weight that makes the effective positive share of ``y`` equal ``share``."""
    if not 0 < share < 1:
        raise ValueError(f"share must be in (0, 1), got {share}")
    return float(share / (1 - share) * modeling.balanced_pos_weight(y))


def _ratio(share: float) -> float:
    """imblearn ``sampling_strategy`` (minority / majority after resampling) for a positive share."""
    return share / (1 - share)


class StratifiedSubsampler(BaseEstimator):
    """Sampler for the undersampling control arm.

    Draws a stratified random subsample of the size an undersampler would produce at
    ``matched_share`` (all positives kept, so ``n = n_pos / matched_share``), but keeps
    the natural class ratio. It is a sampler (``fit_resample``), so inside an imblearn
    pipeline it only acts while fitting, never on validation data.
    """

    def __init__(self, matched_share: float, random_state: int = RS):
        self.matched_share = matched_share
        self.random_state = random_state

    def fit_resample(self, X, y):
        y = np.asarray(y).astype(int)
        n_keep = int(round(y.sum() / self.matched_share))
        if not 0 < n_keep < len(y):
            raise ValueError(f"Subsample size {n_keep} is not smaller than the data ({len(y)})")
        idx, _ = train_test_split(np.arange(len(y)), train_size=n_keep, stratify=y,
                                  random_state=self.random_state)
        idx = np.sort(idx)
        return (X.iloc[idx] if isinstance(X, pd.DataFrame) else X[idx]), y[idx]


# --------------------------------------------------------------------------- #
# Experiment specifications and the cached OOF store
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class OOFSpec:
    """One cross-validated model: a name, its feature list, a per-fold model factory and metadata.

    ``build(y_train_fold)`` returns an unfitted estimator, so class weights can depend on the
    training part of each fold only. ``train_share`` is the effective positive share the model
    is trained at (for the prior correction); ``tag`` identifies the configuration in the cache.
    """

    name: str
    features: tuple[str, ...]
    build: Callable[[np.ndarray], BaseEstimator]
    tag: str
    train_share: float
    n_jobs: int = 1
    method: str = "balanced"
    target_share: float | None = None

    def meta(self) -> dict:
        return {"tag": self.tag, "features": list(self.features), "train_share": round(self.train_share, 6)}


def balanced_spec(model: str, name: str, features: list[str], params: dict | None) -> OOFSpec:
    """The Phase 3A protocol: XGBoost with ``scale_pos_weight = n_neg/n_pos`` or LR with
    ``class_weight="balanced"`` (effective training share 0.5)."""
    feats = tuple(features)
    if model == "xgb":
        def build(y_tr: np.ndarray) -> BaseEstimator:
            return modeling.build_pipeline("xgb", list(feats), params, modeling.balanced_pos_weight(y_tr))
        return OOFSpec(name, feats, build, f"xgb|balanced|{params_hash(params)}", 0.5)
    if model == "lr":
        def build(y_tr: np.ndarray) -> BaseEstimator:
            return modeling.build_lr_pipeline(list(feats))
        return OOFSpec(name, feats, build, "lr|balanced", 0.5, LR_FOLD_JOBS)
    raise ValueError(f"Unknown model {model!r}")


def variant_name(model: str, method: str, share: float | None) -> str:
    """'xgb_natural', 'xgb_rus_20', 'lr_smote_33', ..."""
    return f"{model}_natural" if method == "natural" else f"{model}_{method}_{round(100 * share)}"


def variant_spec(model: str, method: str, share: float | None, features: list[str],
                 params: dict | None, prevalence: float) -> OOFSpec:
    """One cell of the rebalancing sweep (RQ2): model x method x target positive share.

    natural: no rebalancing, equal weights. rus: random undersampling of negatives to ``share``.
    smote: SMOTE oversampling to ``share`` (ordinal/binary codes treated as numeric; NaNs are
    median-imputed with missing indicators first, because SMOTE needs complete rows). weight:
    no resampling, positive weight chosen so that the effective share equals ``share``.
    control: stratified subsample of the RUS size at the natural share.
    """
    feats = list(features)
    if method != "natural" and share is None:
        raise ValueError(f"method {method!r} needs a share")
    rus = lambda: RandomUnderSampler(sampling_strategy=_ratio(share), random_state=RS)  # noqa: E731
    smote = lambda: SMOTE(sampling_strategy=_ratio(share), random_state=RS)  # noqa: E731

    def build(y_tr: np.ndarray) -> BaseEstimator:
        if model == "xgb":
            if method == "natural":
                return modeling.build_pipeline("xgb", feats, params, 1.0)
            if method == "weight":
                return modeling.build_pipeline("xgb", feats, params, weight_for_share(y_tr, share))
            clf = modeling.build_estimator("xgb", feats, params, 1.0)
            if method == "rus":
                return ImbPipeline([("rus", rus()), ("clf", clf)])
            if method == "control":
                return ImbPipeline([("subsample", StratifiedSubsampler(share)), ("clf", clf)])
            if method == "smote":
                return ImbPipeline([("impute", SimpleImputer(strategy="median", add_indicator=True)),
                                    ("smote", smote()), ("clf", clf)])
        if model == "lr":
            if method == "natural":
                return modeling.build_lr_pipeline(feats, class_weight=None)
            if method == "weight":
                return modeling.build_lr_pipeline(feats, class_weight={0: 1.0, 1: weight_for_share(y_tr, share)})
            lr = LogisticRegression(max_iter=2000, random_state=RS)
            prep = modeling.lr_preprocessor(feats)
            if method == "rus":
                return ImbPipeline([("rus", rus()), ("prep", prep), ("clf", lr)])
            if method == "control":
                return ImbPipeline([("subsample", StratifiedSubsampler(share)), ("prep", prep), ("clf", lr)])
            if method == "smote":
                return ImbPipeline([("prep", prep), ("smote", smote()), ("clf", lr)])
        raise ValueError(f"Unknown combination model={model!r}, method={method!r}")

    train_share = prevalence if method in ("natural", "control") else float(share)
    tag = f"{model}|{method}|{share}|{params_hash(params) if model == 'xgb' else 'C=1'}"
    return OOFSpec(variant_name(model, method, share), tuple(feats), build, tag, train_share,
                   LR_FOLD_JOBS if model == "lr" else 1, method, share)


def sweep_specs(model: str, features: list[str], params: dict | None, prevalence: float) -> list[OOFSpec]:
    """Natural setting plus every (method, share) combination of the sweep for one model."""
    specs = [variant_spec(model, "natural", None, features, params, prevalence)]
    for method in RESAMPLING_METHODS:
        for share in SHARES:
            specs.append(variant_spec(model, method, share, features, params, prevalence))
    return specs


def _fit_predict_fold(spec: OOFSpec, X: pd.DataFrame, y: np.ndarray, folds: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Fit ``spec`` on all folds except ``k`` and predict fold ``k``."""
    tr, va = np.flatnonzero(folds != k), np.flatnonzero(folds == k)
    model = spec.build(y[tr]).fit(X.iloc[tr], y[tr])
    return va, model.predict_proba(X.iloc[va])[:, 1]


def oof_proba(spec: OOFSpec, df: pd.DataFrame, folds: np.ndarray) -> np.ndarray:
    """Out-of-fold positive-class probabilities of ``spec`` for every row of ``df``."""
    X = df[list(spec.features)]
    y = df[config.TARGET].to_numpy().astype(int)
    ks = np.unique(folds)
    if spec.n_jobs == 1:
        parts = [_fit_predict_fold(spec, X, y, folds, k) for k in ks]
    else:
        parts = Parallel(n_jobs=spec.n_jobs)(delayed(_fit_predict_fold)(spec, X, y, folds, k) for k in ks)
    out = np.full(len(y), np.nan, dtype="float32")
    for va, p in parts:
        out[va] = p
    if np.isnan(out).any():
        raise RuntimeError(f"{spec.name}: some rows received no OOF prediction")
    return out


def cached_oof_store(path: Path, specs: list[OOFSpec], df: pd.DataFrame, folds: np.ndarray,
                     desc: str = "OOF") -> tuple[pd.DataFrame, list[str]]:
    """OOF probabilities of several specs on the same folds, one column per spec, cached to ``path``.

    A cached column is reused only if its tag, feature list and training share match and the
    rows, labels and folds are identical. Missing columns are computed one spec at a time and the
    file is rewritten after each one, so an interrupted run resumes where it stopped.
    Returns ``(store with columns y, fold, <spec names>, names computed in this call)``.
    """
    names = [s.name for s in specs]
    if len(set(names)) != len(names):
        raise ValueError(f"Duplicate spec names in {path.name}")
    y = df[config.TARGET].to_numpy().astype(int)
    store = pd.DataFrame({"y": y, "fold": folds}, index=df.index)
    meta_path = path.with_suffix(".json")
    meta: dict = {"n": len(df), "specs": {}, "seconds": {}}
    if path.exists() and meta_path.exists():
        old, old_meta = pd.read_parquet(path), json.loads(meta_path.read_text())
        same_rows = (old.index.equals(df.index) and np.array_equal(old["y"].to_numpy(), y)
                     and np.array_equal(old["fold"].to_numpy(), folds))
        if same_rows:
            for s in specs:
                if s.name in old.columns and old_meta["specs"].get(s.name) == s.meta():
                    store[s.name] = old[s.name]
                    meta["specs"][s.name] = s.meta()
                    meta["seconds"][s.name] = old_meta.get("seconds", {}).get(s.name)
    todo = [s for s in specs if s.name not in meta["specs"]]
    for s in tqdm(todo, desc=desc):
        t0 = time.perf_counter()
        store[s.name] = oof_proba(s, df, folds)
        meta["specs"][s.name] = s.meta()
        meta["seconds"][s.name] = round(time.perf_counter() - t0, 1)
        store.to_parquet(path)
        meta_path.write_text(json.dumps(meta, indent=2))
    if not todo and not path.exists():
        store.to_parquet(path)
        meta_path.write_text(json.dumps(meta, indent=2))
    return store[["y", "fold", *names]], [s.name for s in todo]


def cached_bootstrap(path: Path, store: pd.DataFrame, names: list[str], mask: np.ndarray | None = None) -> pd.DataFrame:
    """Paired bootstrap (1,000 resamples, seed 42) of ROC-AUC / PR-AUC for ``names`` on the pooled
    OOF predictions in ``store`` (optionally restricted to ``mask``); cached to ``path``."""
    sub = store if mask is None else store[mask]
    boot, _ = evaluation.cached_paired_bootstrap(
        path, sub["y"].to_numpy(), {n: sub[n].to_numpy() for n in names}, fast=True)
    return boot


# --------------------------------------------------------------------------- #
# Metrics and comparisons
# --------------------------------------------------------------------------- #
OPERATING_METRICS: tuple[str, ...] = ("recall", "precision", "specificity", "accuracy", "balanced_accuracy")


def operating_metrics(y: np.ndarray, proba: np.ndarray, train_share: float, prevalence: float) -> dict[str, float]:
    """Ranking metrics, raw / prior-corrected Brier score, and threshold metrics at 0.5 and at the
    Youden threshold chosen on these (OOF) predictions."""
    y = np.asarray(y).astype(int)
    p = np.asarray(proba, dtype="float64")
    thr = evaluation.youden_threshold(y, p)
    out = {
        "roc_auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "brier_pc": float(brier_score_loss(y, evaluation.prior_correct(p, prevalence, train_share))),
        "mean_proba": float(p.mean()),
        "youden_threshold": thr,
    }
    for label, t in (("t05", 0.5), ("youden", thr)):
        m = evaluation.basic_metrics(y, (p >= t).astype(int))
        for k in OPERATING_METRICS:
            out[f"{k}_{label}"] = m[k]
    return out


def ranking_points(store: pd.DataFrame, names: list[str], mask: np.ndarray | None = None) -> pd.DataFrame:
    """ROC-AUC and PR-AUC of each column on all (or the masked) pooled OOF rows."""
    sub = store if mask is None else store[mask]
    y = sub["y"].to_numpy()
    return pd.DataFrame({n: {"roc_auc": roc_auc_score(y, sub[n]), "pr_auc": average_precision_score(y, sub[n])}
                         for n in names}).T


def ci_table(boot: pd.DataFrame, points: pd.DataFrame) -> pd.DataFrame:
    """Point estimate and percentile 95% CI of ROC-AUC and PR-AUC for every model in ``points``."""
    out = points.copy()
    for metric in ("roc_auc", "pr_auc"):
        cis = evaluation.bootstrap_cis(boot, metric)
        out[f"{metric}_lo"] = cis["lo"].reindex(out.index)
        out[f"{metric}_hi"] = cis["hi"].reindex(out.index)
    return out


def delta_table(boot: pd.DataFrame, points: pd.DataFrame, pairs: list[tuple[str, str]],
                metrics: tuple[str, ...] = ("pr_auc", "roc_auc")) -> pd.DataFrame:
    """Paired bootstrap differences ``a - b`` with 95% CIs for every ``(a, b)`` in ``pairs``."""
    rows = [evaluation.paired_delta(boot, a, b, m, points.loc[a, m] - points.loc[b, m])
            for a, b in pairs for m in metrics]
    return pd.DataFrame(rows)


def ratio_ci(boot: pd.DataFrame, a: str, b: str, metric: str) -> tuple[float, float]:
    """Percentile 95% CI of the paired ratio ``metric(a) / metric(b)``."""
    wide = boot.pivot(index="boot", columns="model", values=metric)
    return evaluation.percentile_ci((wide[a] / wide[b]).to_numpy())


# --------------------------------------------------------------------------- #
# Leave-one-group-out (COMBINED minus one catalogue group)
# --------------------------------------------------------------------------- #
def logo_specs(features: list[str], params: dict) -> tuple[list[OOFSpec], dict[str, list[str]]]:
    """Full COMBINED XGBoost plus one XGBoost per dropped group (Phase 3A protocol, same folds).

    Returns the specs and ``{group label: dropped features}``.
    """
    groups = {f: feature_group(f) for f in features}
    specs = [balanced_spec("xgb", "full", features, params)]
    dropped: dict[str, list[str]] = {}
    for label, group in LOGO_GROUPS.items():
        drop = [f for f in features if groups[f] == group]
        if not drop:
            raise ValueError(f"Group {group!r} has no features in the COMBINED set")
        dropped[label] = drop
        specs.append(balanced_spec("xgb", f"minus_{group}", [f for f in features if f not in drop], params))
    return specs, dropped


# --------------------------------------------------------------------------- #
# Feature-count ablation (H7): SHAP ranking inside each training fold
# --------------------------------------------------------------------------- #
def shap_ranking(pipe: BaseEstimator, X_tr: pd.DataFrame, y_tr: np.ndarray, n: int = SHAP_SAMPLE) -> pd.Series:
    """Mean |SHAP| per feature of a fitted XGBoost pipeline on a stratified ``n``-row sample of
    its own training data (TreeExplainer, log-odds scale), sorted descending."""
    idx, _ = train_test_split(np.arange(len(y_tr)), train_size=min(n, len(y_tr) - 1), stratify=y_tr,
                              random_state=RS)
    values = shap.TreeExplainer(pipe.named_steps["clf"]).shap_values(X_tr.iloc[np.sort(idx)])
    values = np.asarray(values)
    if values.shape != (len(idx), X_tr.shape[1]):
        raise ValueError(f"Unexpected SHAP output shape {values.shape}")
    return pd.Series(np.abs(values).mean(axis=0), index=X_tr.columns).sort_values(ascending=False)


def cached_ablation(df: pd.DataFrame, features: list[str], params: dict, folds: np.ndarray,
                    ks: tuple[int, ...] = ABLATION_KS) -> tuple[pd.DataFrame, pd.DataFrame, bool]:
    """Per fold: fit the full XGBoost, rank features by mean |SHAP| on that fold's training part,
    refit on the top k and predict the held-out fold. The held-out fold is never used for ranking.

    Cached to ``models/p3b_ablation_oof.parquet`` (columns y, fold, k_5, ..., k_all) and
    ``models/p3b_ablation_rank.parquet`` (fold, feature, mean_abs_shap, rank).
    Returns ``(oof, ranks, cached)``.
    """
    oof_path = config.MODEL_DIR / "p3b_ablation_oof.parquet"
    rank_path = config.MODEL_DIR / "p3b_ablation_rank.parquet"
    expected = {"features": features, "params": params_hash(params), "ks": list(ks),
                "shap_sample": SHAP_SAMPLE, "n": len(df)}
    meta_path = oof_path.with_suffix(".json")
    if oof_path.exists() and rank_path.exists() and meta_path.exists():
        if json.loads(meta_path.read_text()) == expected:
            oof = pd.read_parquet(oof_path)
            if oof.index.equals(df.index) and np.array_equal(oof["fold"].to_numpy(), folds):
                return oof, pd.read_parquet(rank_path), True
    X = df[features]
    y = df[config.TARGET].to_numpy().astype(int)
    cols = {f"k_{k}": np.full(len(y), np.nan, dtype="float32") for k in [*ks, "all"]}
    rank_parts = []
    for k_fold in tqdm(np.unique(folds), desc="ablation folds"):
        tr, va = np.flatnonzero(folds != k_fold), np.flatnonzero(folds == k_fold)
        w = modeling.balanced_pos_weight(y[tr])
        full = modeling.build_pipeline("xgb", features, params, w).fit(X.iloc[tr], y[tr])
        cols["k_all"][va] = full.predict_proba(X.iloc[va])[:, 1]
        imp = shap_ranking(full, X.iloc[tr], y[tr])
        rank_parts.append(pd.DataFrame({"fold": int(k_fold), "feature": imp.index,
                                        "mean_abs_shap": imp.to_numpy(), "rank": np.arange(1, len(imp) + 1)}))
        for k in ks:
            top = list(imp.index[:k])
            m = modeling.build_pipeline("xgb", top, params, w).fit(X.iloc[tr][top], y[tr])
            cols[f"k_{k}"][va] = m.predict_proba(X.iloc[va][top])[:, 1]
    oof = pd.DataFrame({"y": y, "fold": folds, **cols}, index=df.index)
    ranks = pd.concat(rank_parts, ignore_index=True)
    oof.to_parquet(oof_path)
    ranks.to_parquet(rank_path)
    meta_path.write_text(json.dumps(expected, indent=2))
    return oof, ranks, False


def consensus_ranking(ranks: pd.DataFrame, top: int = 15) -> pd.DataFrame:
    """Per feature: how many folds put it in the top ``top``, its mean rank and mean |SHAP|."""
    g = ranks.groupby("feature")
    out = pd.DataFrame({
        f"folds_in_top{top}": g["rank"].apply(lambda r: int((r <= top).sum())),
        "mean_rank": g["rank"].mean(),
        "mean_abs_shap": g["mean_abs_shap"].mean(),
    })
    out["group"] = [feature_group(f) for f in out.index]
    return out.sort_values([f"folds_in_top{top}", "mean_rank"], ascending=[False, True])


# --------------------------------------------------------------------------- #
# "What not to do" demo (spec 6.6) -- results are never used for any decision
# --------------------------------------------------------------------------- #
def rebalanced_eval_mask(y: np.ndarray, folds: np.ndarray, seed: int = RS) -> np.ndarray:
    """WRONG protocol (i): in every validation fold keep all positives and an equal number of
    randomly chosen negatives, i.e. evaluate on a 50/50 test set."""
    y = np.asarray(y).astype(int)
    rng = np.random.default_rng(seed)
    keep = np.zeros(len(y), dtype=bool)
    for k in np.unique(folds):
        pos = np.flatnonzero((folds == k) & (y == 1))
        neg = np.flatnonzero((folds == k) & (y == 0))
        keep[pos] = True
        keep[rng.choice(neg, size=len(pos), replace=False)] = True
    return keep


def cached_presplit_smote(df: pd.DataFrame, features: list[str], params: dict) -> tuple[pd.DataFrame, bool]:
    """WRONG protocol (ii): median imputation and SMOTE (to 50%) on the whole training set,
    THEN 5-fold CV on the oversampled data, so synthetic points built from a validation row's
    neighbours end up in the training folds. XGBoost with the tuned params, no extra weights.

    Cached to ``models/p3b_demo_presplit_smote.parquet`` (y, proba, fold, synthetic).
    """
    path = config.MODEL_DIR / "p3b_demo_presplit_smote.parquet"
    meta_path = path.with_suffix(".json")
    expected = {"features": features, "params": params_hash(params), "n": len(df)}
    if path.exists() and meta_path.exists() and json.loads(meta_path.read_text()) == expected:
        return pd.read_parquet(path), True
    y = df[config.TARGET].to_numpy().astype(int)
    X = SimpleImputer(strategy="median").fit_transform(df[features])  # fitted on all rows: part of the mistake
    X_res, y_res = SMOTE(sampling_strategy=1.0, random_state=RS).fit_resample(X, y)
    synthetic = np.r_[np.zeros(len(y), dtype=bool), np.ones(len(y_res) - len(y), dtype=bool)]  # SMOTE appends
    proba = np.full(len(y_res), np.nan, dtype="float32")
    fold = np.full(len(y_res), -1, dtype="int8")
    splits = StratifiedKFold(modeling.N_FOLDS, shuffle=True, random_state=RS).split(X_res, y_res)
    for k, (tr, va) in enumerate(tqdm(list(splits), desc="pre-split SMOTE folds")):
        m = modeling.build_estimator("xgb", features, params, 1.0).fit(X_res[tr], y_res[tr])
        proba[va] = m.predict_proba(X_res[va])[:, 1]
        fold[va] = k
    out = pd.DataFrame({"y": y_res, "proba": proba, "fold": fold, "synthetic": synthetic})
    out.to_parquet(path)
    meta_path.write_text(json.dumps(expected, indent=2))
    return out, False


def protocol_row(name: str, y: np.ndarray, proba: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    """ROC-AUC, PR-AUC and accuracy / precision / recall at ``threshold`` for the demo table."""
    y = np.asarray(y).astype(int)
    m = evaluation.basic_metrics(y, (np.asarray(proba) >= threshold).astype(int), proba)
    return {"protocol": name, "n_eval": len(y), "eval_prevalence": float(y.mean()), "roc_auc": m["roc_auc"],
            "pr_auc": m["pr_auc"], "accuracy": m["accuracy"], "precision": m["precision"], "recall": m["recall"]}


# --------------------------------------------------------------------------- #
# Temporal validation (RQ3)
# --------------------------------------------------------------------------- #
def cached_temporal_fit(train: pd.DataFrame, eval_sets: dict[str, pd.DataFrame], features: list[str],
                        params: dict) -> tuple[pd.DataFrame, bool]:
    """Fit XGBoost (Phase 3A protocol) once on the full 2023 training set and predict each
    evaluation set. Cached to ``models/p3b_temporal_model.joblib`` and
    ``models/p3b_temporal_pred.parquet`` (columns set, y, proba, state)."""
    model_path = config.MODEL_DIR / "p3b_temporal_model.joblib"
    pred_path = config.MODEL_DIR / "p3b_temporal_pred.parquet"
    meta_path = pred_path.with_suffix(".json")
    expected = {"features": features, "params": params_hash(params), "n_train": len(train),
                "sets": {k: len(v) for k, v in eval_sets.items()}}
    if model_path.exists() and pred_path.exists() and meta_path.exists():
        stored = json.loads(meta_path.read_text())
        if all(stored.get(k) == v for k, v in expected.items()):
            return pd.read_parquet(pred_path), True
    y_tr = train[config.TARGET].to_numpy().astype(int)
    t0 = time.perf_counter()
    model = modeling.build_pipeline("xgb", features, params, modeling.balanced_pos_weight(y_tr))
    model.fit(train[features], y_tr)
    fit_seconds = time.perf_counter() - t0
    parts = []
    for name, d in eval_sets.items():
        parts.append(pd.DataFrame({
            "set": name, "y": d[config.TARGET].to_numpy().astype(int),
            "proba": model.predict_proba(d[features])[:, 1].astype("float32"),
            "state": d[config.STATE_COL].to_numpy(),
        }, index=d.index))
    pred = pd.concat(parts)
    joblib.dump(model, model_path, compress=3)
    pred.to_parquet(pred_path)
    meta_path.write_text(json.dumps({**expected, "fit_seconds": fit_seconds}, indent=2))
    return pred, False


def _temporal_metrics(s: evaluation.SortedScores, y: np.ndarray, p_pc: np.ndarray, w: np.ndarray | None) -> dict[str, float]:
    """Weighted ROC-AUC, PR-AUC, prevalence, PR-AUC lift, prior-corrected Brier and calibration-in-the-large."""
    w = np.ones(len(y)) if w is None else w.astype("float64")
    n = w.sum()
    auc, ap = s.auc_ap(w)
    prev = float((w * y).sum() / n)
    mean_pred = float((w * p_pc).sum() / n)
    return {"roc_auc": auc, "pr_auc": ap, "prevalence": prev, "pr_lift": ap / prev,
            "brier_pc": float((w * (p_pc - y) ** 2).sum() / n), "mean_pred": mean_pred,
            "citl": mean_pred - prev, "oe_ratio": prev / mean_pred}


def temporal_bootstrap(sets: dict[str, tuple[np.ndarray, np.ndarray]], prevalence: float, train_share: float,
                       n_boot: int = evaluation.N_BOOT, seed: int = RS) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Point estimates and an independent bootstrap of every evaluation set (2023 test and 2024
    are different people, so the resamples are independent, not paired).

    Probabilities are prior-corrected from the training share to the 2023 training prevalence
    before Brier and calibration are computed (ROC-AUC / PR-AUC are unaffected).
    Returns ``(points indexed by set, long bootstrap frame with a 'set' column)``.
    """
    prepared = {}
    for name, (y, p) in sets.items():
        y = np.asarray(y).astype("float64")
        prepared[name] = (evaluation.SortedScores(y, p), y, evaluation.prior_correct(p, prevalence, train_share))
    points = pd.DataFrame({name: _temporal_metrics(s, y, p_pc, None) for name, (s, y, p_pc) in prepared.items()}).T
    rng = np.random.default_rng(seed)
    rows = []
    for b in tqdm(range(n_boot), desc="temporal bootstrap"):
        for name, (s, y, p_pc) in prepared.items():
            w = np.bincount(rng.integers(0, len(y), len(y)), minlength=len(y))
            rows.append({"boot": b, "set": name, **_temporal_metrics(s, y, p_pc, w)})
    return points, pd.DataFrame(rows)


def cached_temporal_bootstrap(pred: pd.DataFrame, set_masks: dict[str, np.ndarray], prevalence: float,
                              train_share: float) -> tuple[pd.DataFrame, pd.DataFrame, bool]:
    """:func:`temporal_bootstrap` cached to ``models/p3b_temporal_boot.parquet`` (+ points)."""
    boot_path = config.MODEL_DIR / "p3b_temporal_boot.parquet"
    point_path = config.MODEL_DIR / "p3b_temporal_points.parquet"
    meta_path = boot_path.with_suffix(".json")
    expected = {"sets": {k: int(m.sum()) for k, m in set_masks.items()},
                "fingerprint": round(float(pred["proba"].sum()), 3),
                "prevalence": round(prevalence, 8), "train_share": train_share, "n_boot": evaluation.N_BOOT}
    if boot_path.exists() and point_path.exists() and meta_path.exists():
        if json.loads(meta_path.read_text()) == expected:
            return pd.read_parquet(point_path), pd.read_parquet(boot_path), True
    sets = {k: (pred.loc[m, "y"].to_numpy(), pred.loc[m, "proba"].to_numpy()) for k, m in set_masks.items()}
    points, boot = temporal_bootstrap(sets, prevalence, train_share)
    boot.to_parquet(boot_path)
    points.to_parquet(point_path)
    meta_path.write_text(json.dumps(expected, indent=2))
    return points, boot, False


def temporal_delta(boot: pd.DataFrame, points: pd.DataFrame, a: str, b: str, metric: str) -> dict[str, float]:
    """Difference ``metric(a) - metric(b)`` between two independently resampled sets, with 95% CI."""
    wide = boot.pivot(index="boot", columns="set", values=metric)
    lo, hi = evaluation.percentile_ci((wide[a] - wide[b]).to_numpy())
    return {"a": a, "b": b, "metric": metric, "delta": float(points.loc[a, metric] - points.loc[b, metric]),
            "lo": lo, "hi": hi}


# --------------------------------------------------------------------------- #
# Hypothesis verdicts
# --------------------------------------------------------------------------- #
def verdict_greater(lo: float, point: float, threshold: float) -> str:
    """'supported' if the whole CI is above ``threshold``, 'partially' if only the point estimate is."""
    if lo > threshold:
        return "supported"
    return "partially supported" if point > threshold else "not supported"


def verdict_less(hi: float, point: float, threshold: float) -> str:
    """'supported' if the whole CI is below ``threshold``, 'partially' if only the point estimate is."""
    if hi < threshold:
        return "supported"
    return "partially supported" if point < threshold else "not supported"
