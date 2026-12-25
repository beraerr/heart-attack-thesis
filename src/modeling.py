"""Modelling helpers.

Phase 2: logistic-regression baseline pipeline, OOF cross-validation and its cache.
Phase 3: tree-model pipelines (RF, XGBoost, LightGBM, CatBoost), Optuna tuning, cached OOF /
final fits, soft-voting ensemble, learning curves and boosting loss curves.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import optuna
import pandas as pd
from catboost import CatBoostClassifier, Pool
from joblib import Parallel, delayed
from lightgbm import LGBMClassifier
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import MissingIndicator, SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, balanced_accuracy_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, learning_curve, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from tqdm.auto import tqdm
from xgboost import XGBClassifier

from src import config, evaluation
from src.eda import feature_type

N_FOLDS = 5
THRESHOLD_DEFAULT = 0.5


def cv_splitter() -> StratifiedKFold:
    """The 5-fold stratified splitter used for every cross-validation in the project."""
    return StratifiedKFold(N_FOLDS, shuffle=True, random_state=config.RANDOM_STATE)


def lr_preprocessor(features: list[str]) -> ColumnTransformer:
    """Impute (+ missing indicator) -> scale / one-hot. Fitted inside the pipeline only.

    Binary, ordinal and numeric features: median imputation, then standardisation.
    Nominal features: most-frequent imputation, then one-hot encoding. Missing indicators
    of nominal columns stay out of the one-hot step (binary 0/1 flags).
    """
    nominal = [f for f in features if feature_type(f) == "nominal"]
    plain = [f for f in features if f not in nominal]
    blocks = []
    if plain:
        blocks.append(("plain", Pipeline([
            ("impute", SimpleImputer(strategy="median", add_indicator=True)),
            ("scale", StandardScaler()),
        ]), plain))
    if nominal:
        blocks.append(("nominal", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float32)),
        ]), nominal))
        blocks.append(("nominal_missing", MissingIndicator(features="missing-only"), nominal))
    return ColumnTransformer(blocks, remainder="drop", verbose_feature_names_out=False)


def build_lr_pipeline(features: list[str], class_weight: Any = "balanced") -> Pipeline:
    """Preprocessor plus logistic regression.

    ``class_weight="balanced"`` is the Phase 2/3 baseline (effective positive share 0.5).
    Pass ``None`` for equal weights, or ``{0: w_neg, 1: w_pos}`` for another share.
    Every step is fitted on the training part of each fold only.
    """
    return Pipeline([
        ("prep", lr_preprocessor(features)),
        ("clf", LogisticRegression(class_weight=class_weight, max_iter=2000, random_state=config.RANDOM_STATE)),
    ])


def _fit_fold(model: BaseEstimator, X: pd.DataFrame, y: np.ndarray, tr: np.ndarray, va: np.ndarray, fold: int) -> pd.DataFrame:
    """Fit a clone on the training part of one fold and return its validation probabilities."""
    m = clone(model).fit(X.iloc[tr], y[tr])
    proba = m.predict_proba(X.iloc[va])[:, 1]
    return pd.DataFrame({"y": y[va], "proba": proba.astype("float32"), "fold": fold}, index=X.index[va])


def oof_predictions(model: BaseEstimator, df: pd.DataFrame, features: list[str], n_jobs: int = 4) -> pd.DataFrame:
    """Out-of-fold probabilities (columns y, proba, fold) from :func:`cv_splitter`, in ``df`` order."""
    X, y = df[features], df[config.TARGET].to_numpy().astype(int)
    parts = Parallel(n_jobs=n_jobs)(
        delayed(_fit_fold)(model, X, y, tr, va, k)
        for k, (tr, va) in enumerate(cv_splitter().split(X, y))
    )
    return pd.concat(parts).loc[df.index]


def cached_oof(name: str, model: BaseEstimator, df: pd.DataFrame, features: list[str], n_jobs: int = 4) -> tuple[pd.DataFrame, bool]:
    """OOF predictions cached to ``models/p2_lr_oof_{name}.parquet`` (+ a JSON of the feature list).

    The cache is reused only if the feature list and row index match; otherwise it is recomputed.
    Returns ``(oof, loaded_from_cache)``.
    """
    path = config.MODEL_DIR / f"p2_lr_oof_{name}.parquet"
    meta = path.with_suffix(".json")
    if path.exists() and meta.exists():
        cached = pd.read_parquet(path)
        if json.loads(meta.read_text()) == features and cached.index.equals(df.index):
            return cached, True
    oof = oof_predictions(model, df, features, n_jobs)
    oof.to_parquet(path)
    meta.write_text(json.dumps(features))
    return oof, False


def fold_metrics(oof: pd.DataFrame) -> pd.DataFrame:
    """ROC-AUC, PR-AUC, Brier score and balanced accuracy (threshold 0.5) for each CV fold."""
    rows = []
    for fold, g in oof.groupby("fold"):
        rows.append(
            {
                "fold": fold,
                "roc_auc": roc_auc_score(g["y"], g["proba"]),
                "pr_auc": average_precision_score(g["y"], g["proba"]),
                "brier": brier_score_loss(g["y"], g["proba"]),
                "balanced_accuracy": balanced_accuracy_score(g["y"], g["proba"] >= THRESHOLD_DEFAULT),
            }
        )
    return pd.DataFrame(rows)


def summarise(metrics: pd.DataFrame) -> pd.Series:
    """Mean and std over folds as ``{metric}_mean`` / ``{metric}_std``."""
    cols = [c for c in metrics.columns if c != "fold"]
    return pd.concat([metrics[cols].mean().add_suffix("_mean"), metrics[cols].std(ddof=1).add_suffix("_std")])


def dummy_model() -> DummyClassifier:
    """Majority-class baseline that outputs the training prevalence as probability."""
    return DummyClassifier(strategy="prior")


youden_threshold = evaluation.youden_threshold  # kept here for the Phase 2 notebook


def odds_ratio_table(pipe: Pipeline) -> pd.DataFrame:
    """Odds ratios of a fitted LR pipeline, one per transformed column.

    Numeric/ordinal/binary columns are standardised, so the odds ratio is per +1 SD; one-hot
    columns give the odds ratio of the category being present; ``missingindicator_*`` columns
    give the odds ratio of the value being missing.
    """
    names = pipe.named_steps["prep"].get_feature_names_out()
    coef = pipe.named_steps["clf"].coef_.ravel()
    out = pd.DataFrame({"term": names, "coef": coef, "odds_ratio": np.exp(coef)})
    return out.reindex(out["coef"].abs().sort_values(ascending=False).index).reset_index(drop=True)


def cached_final_odds_ratios(name: str, df: pd.DataFrame, features: list[str]) -> tuple[pd.DataFrame, bool]:
    """Odds ratios of the LR fitted on all of ``df`` (training set), cached to ``models/``."""
    path = config.MODEL_DIR / f"p2_lr_oddsratios_{name}.parquet"
    meta = path.with_suffix(".json")
    if path.exists() and meta.exists() and json.loads(meta.read_text()) == features:
        return pd.read_parquet(path), True
    pipe = build_lr_pipeline(features).fit(df[features], df[config.TARGET].astype(int))
    table = odds_ratio_table(pipe)
    table.to_parquet(path)
    meta.write_text(json.dumps(features))
    return table, False


# --------------------------------------------------------------------------- #
# Phase 3: model registry (spec 6.1)
# --------------------------------------------------------------------------- #
TUNE_SUBSAMPLE = 100_000  # stratified subsample of train used for tuning and learning curves
TUNE_FOLDS = 3
N_TRIALS = 30
RF_MAX_SAMPLES = 0.3
LC_TRAIN_SIZES = np.linspace(0.1, 1.0, 5)  # learning-curve sizes, as shares of the training folds
LOSS_VALID_SIZE = 0.2  # inner validation share of train for the boosting loss curves
LOSS_EXTRA_FACTOR = 1.5  # loss curves run 50% past the tuned number of trees
CAT_MISSING_CODE = -1  # CatBoost needs integer categories, so NaN becomes its own level


@dataclass(frozen=True)
class ModelInfo:
    """Display label, simplicity rank (1 = simplest, used as the last selection tie-break)
    and the imbalance handling of one model family."""

    key: str
    label: str
    complexity: int
    imbalance: str


MODEL_INFO: dict[str, ModelInfo] = {m.key: m for m in [
    ModelInfo("dummy", "Dummy (prior)", 0, "none; predicts the training prevalence"),
    ModelInfo("lr", "Logistic regression", 1, 'class_weight="balanced"'),
    ModelInfo("rf", "Random forest", 2, 'class_weight="balanced_subsample", max_samples=0.3'),
    ModelInfo("xgb", "XGBoost", 3, 'scale_pos_weight = n_neg / n_pos, tree_method="hist"'),
    ModelInfo("lgbm", "LightGBM", 3, "scale_pos_weight = n_neg / n_pos"),
    ModelInfo("cat", "CatBoost", 3, 'auto_class_weights="Balanced", native categoricals'),
    ModelInfo("ensemble", "Soft-voting ensemble", 4, "inherited from its (class-weighted) members"),
]}
TREE_KEYS: tuple[str, ...] = ("rf", "xgb", "lgbm", "cat")
BOOSTING_KEYS: tuple[str, ...] = ("xgb", "lgbm", "cat")
ITERATION_PARAM: dict[str, str] = {"xgb": "n_estimators", "lgbm": "n_estimators", "cat": "iterations"}

# Tuned hyperparameters: name -> (kind, low, high, log scale). This dict drives both the
# Optuna suggestions and the search-space table, so the two cannot diverge.
SEARCH_SPACES: dict[str, dict[str, tuple[str, float, float, bool]]] = {
    "rf": {
        "n_estimators": ("int", 200, 500, False),
        "max_depth": ("int", 6, 24, False),
        "min_samples_leaf": ("int", 5, 200, True),
        "max_features": ("float", 0.1, 0.7, False),
    },
    "xgb": {
        "n_estimators": ("int", 100, 1000, False),
        "learning_rate": ("float", 0.01, 0.3, True),
        "max_depth": ("int", 3, 10, False),
        "min_child_weight": ("float", 1.0, 50.0, True),
        "subsample": ("float", 0.5, 1.0, False),
        "colsample_bytree": ("float", 0.4, 1.0, False),
        "reg_lambda": ("float", 1e-3, 10.0, True),
        "reg_alpha": ("float", 1e-3, 10.0, True),
    },
    "lgbm": {
        "n_estimators": ("int", 100, 1000, False),
        "learning_rate": ("float", 0.01, 0.3, True),
        "num_leaves": ("int", 15, 255, True),
        "min_child_samples": ("int", 10, 300, True),
        "subsample": ("float", 0.5, 1.0, False),
        "colsample_bytree": ("float", 0.4, 1.0, False),
        "reg_lambda": ("float", 1e-3, 10.0, True),
        "reg_alpha": ("float", 1e-3, 10.0, True),
    },
    "cat": {
        "iterations": ("int", 200, 1000, False),
        "learning_rate": ("float", 0.01, 0.3, True),
        "depth": ("int", 4, 8, False),
        "l2_leaf_reg": ("float", 1.0, 10.0, True),
        "random_strength": ("float", 0.1, 10.0, True),
    },
}
# Fixed (not tuned) settings. scale_pos_weight is added at build time from the labels.
FIXED_PARAMS: dict[str, dict[str, Any]] = {
    "rf": {"class_weight": "balanced_subsample", "max_samples": RF_MAX_SAMPLES,
           "n_jobs": -1, "random_state": config.RANDOM_STATE},
    "xgb": {"tree_method": "hist", "eval_metric": "logloss", "n_jobs": -1, "random_state": config.RANDOM_STATE},
    "lgbm": {"subsample_freq": 1, "n_jobs": -1, "random_state": config.RANDOM_STATE, "verbose": -1},
    "cat": {"auto_class_weights": "Balanced", "thread_count": -1, "random_seed": config.RANDOM_STATE,
            "verbose": 0, "allow_writing_files": False},
}
KEY_PARAMS: dict[str, list[str]] = {
    "rf": ["n_estimators", "max_depth", "min_samples_leaf", "max_features"],
    "xgb": ["n_estimators", "learning_rate", "max_depth", "min_child_weight"],
    "lgbm": ["n_estimators", "learning_rate", "num_leaves", "min_child_samples"],
    "cat": ["iterations", "learning_rate", "depth", "l2_leaf_reg"],
}


def nominal_features(features: list[str]) -> list[str]:
    """The nominal (unordered categorical) columns among ``features``."""
    return [f for f in features if feature_type(f) == "nominal"]


def balanced_pos_weight(y: np.ndarray) -> float:
    """``n_neg / n_pos``: the positive-class weight that balances both classes."""
    y = np.asarray(y).astype(int)
    n_pos = int(y.sum())
    if n_pos == 0 or n_pos == len(y):
        raise ValueError("Both classes are needed to compute a class weight")
    return float((len(y) - n_pos) / n_pos)


def train_positive_share(key: str, y: np.ndarray) -> float:
    """Effective positive share ``pi_s`` a model of family ``key`` is trained at (for prior correction).

    The Dummy model is unweighted (``pi_s = pi``). Every other model uses balanced class weights
    (``w_pos / w_neg = n_neg / n_pos``), which gives ``pi_s = 0.5``; for the random forest this
    holds per bootstrap sample (``balanced_subsample``).
    """
    pi = float(np.mean(y))
    w_pos = 1.0 if key == "dummy" else balanced_pos_weight(y)
    return evaluation.effective_positive_share(pi, w_pos, 1.0)


class CategoricalCodes(TransformerMixin, BaseEstimator):
    """Cast nominal columns to integer codes, with missing values as their own level (-1).

    CatBoost's ``cat_features`` must be integers or strings. The transformer is stateless,
    so it learns nothing from the data it is fitted on.
    """

    def __init__(self, columns: list[str]):
        self.columns = columns

    def fit(self, X: pd.DataFrame, y: Any = None) -> "CategoricalCodes":
        missing = set(self.columns) - set(X.columns)
        if missing:
            raise ValueError(f"CategoricalCodes: columns not in X: {sorted(missing)}")
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.copy()
        for c in self.columns:
            out[c] = out[c].fillna(CAT_MISSING_CODE).astype("int32")
        return out


def build_estimator(key: str, features: list[str], params: dict | None = None, pos_weight: float | None = None) -> BaseEstimator:
    """Bare classifier of a tree family with fixed settings + ``params`` (tuned values)."""
    p = {**FIXED_PARAMS[key], **(params or {})}
    if key in ("xgb", "lgbm"):
        if pos_weight is None:
            raise ValueError(f"{key} needs pos_weight (use balanced_pos_weight(y_train))")
        p["scale_pos_weight"] = pos_weight
    if key == "rf":
        return RandomForestClassifier(**p)
    if key == "xgb":
        return XGBClassifier(**p)
    if key == "lgbm":
        return LGBMClassifier(**p)
    if key == "cat":
        # A tuple, because sklearn.clone rejects CatBoost's internal copy of a list.
        return CatBoostClassifier(cat_features=tuple(nominal_features(features)), **p)
    raise ValueError(f"Unknown tree model {key!r}; expected one of {TREE_KEYS}")


def build_pipeline(key: str, features: list[str], params: dict | None = None, pos_weight: float | None = None) -> Pipeline:
    """Model pipeline of family ``key`` on ``features`` (the input is ``df[features]``).

    LR is the Phase 2 baseline pipeline (imputation + indicators -> scaling / one-hot). Tree
    models get the raw columns and handle NaN natively; ordinal codes stay numeric. CatBoost
    additionally receives the nominal columns as native categoricals.
    """
    if key == "dummy":
        return Pipeline([("clf", dummy_model())])
    if key == "lr":
        return build_lr_pipeline(features)
    steps: list[tuple[str, Any]] = []
    if key == "cat":
        steps.append(("cat_codes", CategoricalCodes(nominal_features(features))))
    steps.append(("clf", build_estimator(key, features, params, pos_weight)))
    return Pipeline(steps)


def key_params_str(key: str, params: dict | None) -> str:
    """Short 'name=value' summary of the most important hyperparameters (comparison table)."""
    if key == "dummy":
        return 'strategy="prior"'
    if key == "lr":
        return "L2, C=1.0, lbfgs"
    if params is None:
        raise ValueError(f"{key} needs params")
    return ", ".join(f"{p}={params[p]:.3g}" if isinstance(params[p], float) else f"{p}={params[p]}" for p in KEY_PARAMS[key])


# --------------------------------------------------------------------------- #
# Phase 3: tuning (spec 6.2)
# --------------------------------------------------------------------------- #
def stratified_subsample(df: pd.DataFrame, n: int = TUNE_SUBSAMPLE) -> pd.DataFrame:
    """Stratified (by target) random subsample of ``n`` rows, in original row order."""
    sub, _ = train_test_split(df, train_size=n, stratify=df[config.TARGET], random_state=config.RANDOM_STATE)
    return sub.sort_index()


def search_space_table() -> pd.DataFrame:
    """One row per tuned or fixed hyperparameter of every tree model."""
    rows = []
    for key, space in SEARCH_SPACES.items():
        for name, (kind, lo, hi, log) in space.items():
            rows.append({"model": MODEL_INFO[key].label, "parameter": name, "type": kind,
                         "low": lo, "high": hi, "log_scale": log, "fixed_value": ""})
        fixed = dict(FIXED_PARAMS[key])
        if key in ("xgb", "lgbm"):
            fixed["scale_pos_weight"] = "n_neg / n_pos"
        for name, value in fixed.items():
            rows.append({"model": MODEL_INFO[key].label, "parameter": name, "type": "fixed",
                         "low": np.nan, "high": np.nan, "log_scale": np.nan, "fixed_value": str(value)})
    return pd.DataFrame(rows)


def suggest_params(trial: optuna.Trial, key: str) -> dict[str, Any]:
    """Draw one configuration of ``key`` from :data:`SEARCH_SPACES`."""
    out: dict[str, Any] = {}
    for name, (kind, lo, hi, log) in SEARCH_SPACES[key].items():
        if kind == "int":
            out[name] = trial.suggest_int(name, int(lo), int(hi), log=log)
        else:
            out[name] = trial.suggest_float(name, float(lo), float(hi), log=log)
    return out


def tuning_cv() -> StratifiedKFold:
    """The 3-fold stratified splitter used for tuning and learning curves."""
    return StratifiedKFold(TUNE_FOLDS, shuffle=True, random_state=config.RANDOM_STATE)


def cv_pr_auc(pipe: BaseEstimator, X: pd.DataFrame, y: np.ndarray) -> list[float]:
    """PR-AUC on each validation fold of :func:`tuning_cv` (a fresh clone is fitted per fold)."""
    scores = []
    for tr, va in tuning_cv().split(X, y):
        m = clone(pipe).fit(X.iloc[tr], y[tr])
        scores.append(float(average_precision_score(y[va], m.predict_proba(X.iloc[va])[:, 1])))
    return scores


def study_path(key: str) -> Path:
    return config.MODEL_DIR / f"p3_study_{key}.db"


def params_path(key: str) -> Path:
    return config.MODEL_DIR / f"p3_params_{key}.json"


def load_study(key: str) -> optuna.Study:
    """Open (or create) the persistent Optuna study of ``key`` (TPE, seed 42, maximise PR-AUC)."""
    return optuna.create_study(
        study_name=f"p3_{key}", storage=f"sqlite:///{study_path(key).as_posix()}", direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=config.RANDOM_STATE), load_if_exists=True,
    )


def tune(key: str, sub: pd.DataFrame, features: list[str], n_trials: int = N_TRIALS) -> tuple[dict, optuna.Study, bool]:
    """Tune ``key`` with Optuna on ``sub`` (objective: mean 3-fold PR-AUC); cached.

    If ``models/p3_params_{key}.json`` exists it is returned without running anything. The
    study lives in ``models/p3_study_{key}.db``, so an interrupted run resumes and only the
    missing trials (up to ``n_trials`` completed ones) are run. Returns ``(params, study, cached)``.
    """
    study = load_study(key)
    if params_path(key).exists():
        return json.loads(params_path(key).read_text())["params"], study, True
    X, y = sub[features], sub[config.TARGET].to_numpy().astype(int)
    pos_weight = balanced_pos_weight(y)

    def objective(trial: optuna.Trial) -> float:
        scores = cv_pr_auc(build_pipeline(key, features, suggest_params(trial, key), pos_weight), X, y)
        trial.set_user_attr("fold_pr_auc", scores)
        return float(np.mean(scores))

    done = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    if len(done) < n_trials:
        study.optimize(objective, n_trials=n_trials - len(done), show_progress_bar=True)
    done = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    payload = {
        "model": key, "params": study.best_params, "best_cv_pr_auc": study.best_value,
        "n_trials": len(done), "n_rows": len(sub), "features": features,
        "tuning_seconds": float(sum((t.datetime_complete - t.datetime_start).total_seconds() for t in done)),
    }
    params_path(key).write_text(json.dumps(payload, indent=2))
    return study.best_params, study, False


# --------------------------------------------------------------------------- #
# Phase 3: cached OOF predictions and final fits (spec 6.5)
# --------------------------------------------------------------------------- #
def _meta_ok(meta_path: Path, expected: dict) -> dict | None:
    """Stored metadata if it exists and agrees with ``expected`` on every key, else None."""
    if not meta_path.exists():
        return None
    stored = json.loads(meta_path.read_text())
    return stored if all(stored.get(k) == v for k, v in expected.items()) else None


def cached_oof_tuned(key: str, pipe: BaseEstimator, df: pd.DataFrame, features: list[str], params: dict | None) -> tuple[pd.DataFrame, bool]:
    """5-fold OOF probabilities (same folds as Phase 2) cached to ``models/p3_oof_{key}.parquet``.

    Folds run one after another (each model already uses all cores). The cache is reused only
    if features, params and the row index match. Returns ``(oof, loaded_from_cache)``.
    """
    path = config.MODEL_DIR / f"p3_oof_{key}.parquet"
    expected = {"features": features, "params": params}
    if path.exists() and _meta_ok(path.with_suffix(".json"), expected) is not None:
        cached = pd.read_parquet(path)
        if cached.index.equals(df.index):
            return cached, True
    X, y = df[features], df[config.TARGET].to_numpy().astype(int)
    splits = list(enumerate(cv_splitter().split(X, y)))
    t0 = time.perf_counter()
    parts = [_fit_fold(pipe, X, y, tr, va, k) for k, (tr, va) in tqdm(splits, desc=f"OOF {key}")]
    oof = pd.concat(parts).loc[df.index]
    oof.to_parquet(path)
    path.with_suffix(".json").write_text(json.dumps({**expected, "seconds": time.perf_counter() - t0}, indent=2))
    return oof, False


def cached_final_fit(key: str, pipe: BaseEstimator, train: pd.DataFrame, test: pd.DataFrame,
                     features: list[str], params: dict | None) -> dict[str, Any]:
    """Fit ``pipe`` on the full training set once; cache the model and its train / test probabilities.

    Files: ``models/p3_final_{key}.joblib`` (fitted pipeline), ``.json`` (metadata incl. fit time)
    and ``models/p3_pred_{key}.parquet`` (columns ``split`` in {train, test}, ``proba``).
    Returns ``{"pred", "fit_seconds", "model_path", "cached"}``; the model itself is loaded lazily.
    """
    model_path = config.MODEL_DIR / f"p3_final_{key}.joblib"
    pred_path = config.MODEL_DIR / f"p3_pred_{key}.parquet"
    expected = {"features": features, "params": params, "n_train": len(train), "n_test": len(test)}
    stored = _meta_ok(model_path.with_suffix(".json"), expected)
    if stored is not None and model_path.exists() and pred_path.exists():
        return {"pred": pd.read_parquet(pred_path), "fit_seconds": stored["fit_seconds"],
                "model_path": model_path, "cached": True}
    t0 = time.perf_counter()
    model = clone(pipe).fit(train[features], train[config.TARGET].to_numpy().astype(int))
    fit_seconds = time.perf_counter() - t0
    pred = pd.concat([
        pd.DataFrame({"split": "train", "proba": model.predict_proba(train[features])[:, 1].astype("float32")}, index=train.index),
        pd.DataFrame({"split": "test", "proba": model.predict_proba(test[features])[:, 1].astype("float32")}, index=test.index),
    ])
    joblib.dump(model, model_path, compress=3)
    pred.to_parquet(pred_path)
    model_path.with_suffix(".json").write_text(json.dumps({**expected, "fit_seconds": fit_seconds}, indent=2))
    return {"pred": pred, "fit_seconds": fit_seconds, "model_path": model_path, "cached": False}


class SoftVotingEnsemble(ClassifierMixin, BaseEstimator):
    """Soft voting: the mean of the members' positive-class probabilities.

    All members are trained with balanced class weights, so the average keeps ``pi_s = 0.5``.
    """

    def __init__(self, members: list[tuple[str, BaseEstimator]]):
        self.members = members

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "SoftVotingEnsemble":
        self.fitted_ = [(name, clone(m).fit(X, y)) for name, m in self.members]
        self.classes_ = np.array([0, 1])
        return self

    @classmethod
    def from_fitted(cls, members: list[tuple[str, BaseEstimator]]) -> "SoftVotingEnsemble":
        """Wrap already fitted members without refitting them."""
        ens = cls(members)
        ens.fitted_ = list(members)
        ens.classes_ = np.array([0, 1])
        return ens

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        p = np.mean([m.predict_proba(X)[:, 1] for _, m in self.fitted_], axis=0)
        return np.column_stack([1 - p, p])

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= THRESHOLD_DEFAULT).astype(int)


def ensemble_members(oof_pr_auc: dict[str, float], k: int = 2) -> list[str]:
    """The ``k`` tree models with the highest OOF PR-AUC (selection on train data only)."""
    trees = {m: v for m, v in oof_pr_auc.items() if m in TREE_KEYS}
    if len(trees) < k:
        raise ValueError(f"Need at least {k} tree models for the ensemble, got {sorted(trees)}")
    return sorted(trees, key=trees.get, reverse=True)[:k]


# --------------------------------------------------------------------------- #
# Phase 3: overfitting diagnostics (spec 6.5)
# --------------------------------------------------------------------------- #
def cached_learning_curve(key: str, pipe: BaseEstimator, sub: pd.DataFrame, features: list[str], params: dict | None) -> pd.DataFrame:
    """Learning curve (PR-AUC) on the tuning subsample: 5 training sizes x 3 stratified folds.

    The training subsets are drawn at random (``shuffle=True``) because the rows are stored in
    state order. Cached to ``models/p3_lc_{key}.parquet``; long format with columns
    ``train_size, fold, train_pr_auc, valid_pr_auc``.
    """
    path = config.MODEL_DIR / f"p3_lc_{key}.parquet"
    expected = {"features": features, "params": params, "n_rows": len(sub)}
    if path.exists() and _meta_ok(path.with_suffix(".json"), expected) is not None:
        return pd.read_parquet(path)
    X, y = sub[features], sub[config.TARGET].to_numpy().astype(int)
    sizes, tr, va = learning_curve(
        pipe, X, y, train_sizes=LC_TRAIN_SIZES, cv=tuning_cv(), scoring="average_precision",
        shuffle=True, random_state=config.RANDOM_STATE, n_jobs=1,
    )
    out = pd.DataFrame([
        {"train_size": int(n), "fold": f, "train_pr_auc": float(tr[i, f]), "valid_pr_auc": float(va[i, f])}
        for i, n in enumerate(sizes) for f in range(tr.shape[1])
    ])
    out.to_parquet(path)
    path.with_suffix(".json").write_text(json.dumps(expected, indent=2))
    return out


def cached_loss_curve(key: str, train: pd.DataFrame, features: list[str], params: dict) -> pd.DataFrame:
    """Class-weighted log loss per boosting iteration on an inner 80/20 split of the training set.

    The model is refitted with ``LOSS_EXTRA_FACTOR`` times the tuned number of trees, so the
    curve also shows what more iterations would have done. Both curves use the balanced weights
    the model is trained with, i.e. they show the loss actually being optimised. The test set
    is not involved. Cached to ``models/p3_loss_{key}.parquet`` (``iteration, split, logloss``).
    """
    if key not in BOOSTING_KEYS:
        raise ValueError(f"Loss curves are defined for boosting models {BOOSTING_KEYS}, got {key!r}")
    path = config.MODEL_DIR / f"p3_loss_{key}.parquet"
    expected = {"features": features, "params": params}
    if path.exists() and _meta_ok(path.with_suffix(".json"), expected) is not None:
        return pd.read_parquet(path)
    tr, va = train_test_split(train, test_size=LOSS_VALID_SIZE, stratify=train[config.TARGET],
                              random_state=config.RANDOM_STATE)
    X_tr, X_va = tr[features], va[features]
    y_tr, y_va = tr[config.TARGET].to_numpy().astype(int), va[config.TARGET].to_numpy().astype(int)
    pos_weight = balanced_pos_weight(y_tr)
    w_tr, w_va = np.where(y_tr == 1, pos_weight, 1.0), np.where(y_va == 1, pos_weight, 1.0)
    n_iter = int(round(params[ITERATION_PARAM[key]] * LOSS_EXTRA_FACTOR))
    est = build_estimator(key, features, {**params, ITERATION_PARAM[key]: n_iter}, pos_weight)
    if key == "xgb":
        est.fit(X_tr, y_tr, eval_set=[(X_tr, y_tr), (X_va, y_va)], sample_weight_eval_set=[w_tr, w_va], verbose=False)
        res = est.evals_result()
        curves = {"train": res["validation_0"]["logloss"], "valid": res["validation_1"]["logloss"]}
    elif key == "lgbm":
        # A copy of X_tr, so LightGBM evaluates it as a weighted eval set rather than as the
        # (unweighted) training data.
        est.fit(X_tr, y_tr, eval_set=[(X_tr.copy(), y_tr), (X_va, y_va)], eval_names=["train", "valid"],
                eval_sample_weight=[w_tr, w_va], eval_metric="binary_logloss")
        curves = {s: est.evals_result_[s]["binary_logloss"] for s in ("train", "valid")}
    else:
        codes = CategoricalCodes(nominal_features(features)).fit(X_tr)
        X_tr_c, X_va_c = codes.transform(X_tr), codes.transform(X_va)
        est.fit(X_tr_c, y_tr, eval_set=Pool(X_va_c, y_va, cat_features=nominal_features(features)))
        res = est.get_evals_result()
        curves = {"train": res["learn"]["Logloss"], "valid": res["validation"]["Logloss"]}
    out = pd.concat([pd.DataFrame({"iteration": np.arange(1, len(v) + 1), "split": s, "logloss": v})
                     for s, v in curves.items()], ignore_index=True)
    out.to_parquet(path)
    path.with_suffix(".json").write_text(json.dumps({**expected, "n_iterations": n_iter}, indent=2))
    return out
