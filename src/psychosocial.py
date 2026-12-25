"""Phase 5 helpers: does psychosocial information add to clinical information?

Every analysis uses respondents who answered ALL questions of the locked feature list, and every
model of a comparison is trained and scored on exactly the same people. Files of earlier phases are
only read (tuned XGBoost parameters, train/test row indices), never changed.
"""
from __future__ import annotations

import json
import logging

import numpy as np
import pandas as pd
import pyreadstat
from sklearn.metrics import average_precision_score, roc_auc_score

from src import config, data, evaluation, features, modeling

logger = logging.getLogger(__name__)
Y = config.TARGET

# --------------------------------------------------------------------------- #
# Locked feature list (fixed before any result was seen)
# --------------------------------------------------------------------------- #
# Not used on purpose: n_comorbidities (counts depression), poor_health_days (contains MENTHLTH),
# DECIDE / DIFFALON ("physical, mental, or emotional condition" in one question).
BLOCKS: dict[str, list[str]] = {
    "base": ["_AGEG5YR", "is_female"],
    "clinical": [
        "CVDSTRK3", "diabetes_status", "bp_treated", "chol_status", "ASTHMA3", "CHCCOPD3", "CHCKDNY2",
        "HAVARTH4", "CHCSCNC1", "CHCOCNC1",                                          # diseases
        "GENHLTH", "PHYSHLTH", "_BMI5", "DIFFWALK", "DIFFDRES", "DEAF", "BLIND",     # general condition
        "_SMOKER3", "ECIGNOW2", "DRNKANY6", "_RFBING6", "_TOTINDA",                  # lifestyle
    ],
    "psychological": ["SDHSTRE1", "MENTHLTH", "ADDEPEV3", "SDLONELY", "EMTSUPRT", "LSATISFY"],
    "hardship": ["SDHBILLS", "SDHUTILS", "SDHFOOD1", "FOODSTMP", "SDHEMPLY", "SDHTRNSP", "MEDCOST1"],
    "position": ["INCOME3", "EDUCA", "EMPLOY1", "MARITAL", "RENTHOM1"],
}
PSYCHOSOCIAL_BLOCKS = ("psychological", "hardship", "position")
ALL_FEATURES: list[str] = [f for b in BLOCKS.values() for f in b]

# Features that a survey year does not contain (checked against the CDC variable layouts).
ABSENT: dict[int, tuple[str, ...]] = {
    2022: ("SDLONELY", "bp_treated", "chol_status"),
    2023: (),
    2025: ("SDHSTRE1",),
}
RENAMES: dict[int, dict[str, str]] = {2022: {}, 2023: {}, 2025: {"ECIGNOW3": "ECIGNOW2"}}  # file name -> 2023 name
AGE_EDGES, AGE_LABELS = [0, 5, 7, 9, 11, 13], ["18-44", "45-54", "55-64", "65-74", "75+"]


def available(year: int, names: list[str] | None = None) -> list[str]:
    """Locked features (or ``names``) that exist in ``year``."""
    return [f for f in (names or ALL_FEATURES) if f not in ABSENT[year]]


def feature_sets(year: int = 2023) -> dict[str, list[str]]:
    """Feature lists of all compared models, restricted to the features of ``year``."""
    b = BLOCKS
    psychosocial = [f for k in PSYCHOSOCIAL_BLOCKS for f in b[k]]
    sets = {
        "base": b["base"],
        "clinical": b["base"] + b["clinical"],
        "psychosocial": b["base"] + psychosocial,
        "combined": b["base"] + b["clinical"] + psychosocial,
    }
    for k in PSYCHOSOCIAL_BLOCKS:
        sets[f"base+{k}"] = b["base"] + b[k]
        sets[f"clinical+{k}"] = sets["clinical"] + b[k]
        sets[f"combined-{k}"] = [f for f in sets["combined"] if f not in b[k]]
    if "SDHSTRE1" not in ABSENT[year]:
        sets["base+stress"] = b["base"] + ["SDHSTRE1"]
        sets["clinical+stress"] = sets["clinical"] + ["SDHSTRE1"]
        sets["combined-stress"] = [f for f in sets["combined"] if f != "SDHSTRE1"]
    sets["combined-EMPLOY1"] = [f for f in sets["combined"] if f != "EMPLOY1"]
    return {k: available(year, v) for k, v in sets.items()}


# --------------------------------------------------------------------------- #
# Loading and cleaning
# --------------------------------------------------------------------------- #
def _raw_columns(year: int) -> list[str]:
    """Raw columns (2023 names) behind the target and the features of ``year``."""
    cols = [Y, config.STATE_COL]
    for f in available(year):
        cols += config.DERIVED_BY_NAME[f].sources if f in config.DERIVED_BY_NAME else (f,)
    return list(dict.fromkeys(cols))


def load_year(year: int) -> pd.DataFrame:
    """Decoded features and 0/1 target of one year; rows without a target answer are dropped.

    Codes are checked and decoded with the same rules as in Phase 2. A missing column or an
    unknown code raises. The row index is the row number of the XPT file, as in ``load_raw``.
    """
    cache = config.DATA_INTERIM / f"p5_raw_{year}.parquet"
    need = _raw_columns(year)
    if cache.exists():
        raw = pd.read_parquet(cache)
    else:
        to_file = {new: old for old, new in RENAMES[year].items()}
        in_file = set(data.list_xpt_columns(year))
        missing = [c for c in need if to_file.get(c, c) not in in_file]
        if missing:
            raise KeyError(f"LLCP{year}.XPT lacks expected columns: {missing}")
        raw, _ = pyreadstat.read_xport(str(data.xpt_path(year)), usecols=[to_file.get(c, c) for c in need],
                                       encoding=data.XPT_ENCODING)
        raw = raw.rename(columns=RENAMES[year]).astype("float32")
        raw.to_parquet(cache)
    if set(need) - set(raw.columns):
        raise KeyError(f"{cache.name} is outdated; delete it and run again")
    check = features.validate_codes(raw, year)
    bad = check[check["n_unexpected_rows"] > 0]
    if len(bad):
        raise ValueError(f"Unexpected codes in {year}:\n{bad.to_string(index=False)}")
    target = features.make_target(raw[Y])
    raw = raw[target.notna()]
    d = pd.DataFrame({c: features._decode_column(raw[c], config.CATALOGUE_BY_NAME[c]) for c in need if c != Y})
    d["_BMI5"] = d["_BMI5"].where(d["_BMI5"].between(features.BMI_MIN, features.BMI_MAX))
    out = d.assign(**features._derive(d))[[config.STATE_COL, *available(year)]].copy()
    out[Y] = target.loc[out.index].astype(int)
    return out


def split_2023(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The train/test split of Phase 2, by row index, so no earlier test row is ever trained on."""
    parts = []
    for name in ("train", "test"):
        idx = pd.read_parquet(config.DATA_PROCESSED / f"{name}.parquet", columns=[Y])
        part = df.loc[idx.index]
        if not np.array_equal(part[Y].to_numpy(), idx[Y].to_numpy().astype(int)):
            raise ValueError(f"Targets of {name}.parquet do not match LLCP2023.XPT row by row")
        parts.append(part)
    if len(parts[0]) + len(parts[1]) != len(df):
        raise ValueError("train.parquet and test.parquet do not cover the cleaned 2023 data")
    return parts[0], parts[1]


def complete(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Respondents with an answer to every column in ``cols``."""
    return df[df[cols].notna().all(axis=1)]


def attrition(df: pd.DataFrame, year: int = 2023) -> pd.DataFrame:
    """Respondents left after requiring complete answers block by block."""
    rows, keep = [{"step": "answered the heart attack question", "n": len(df), "mi": int(df[Y].sum())}], df
    for block in ("hardship", "psychological", "position", "clinical", "base"):
        keep = complete(keep, available(year, BLOCKS[block]))
        rows.append({"step": f"+ complete {block}", "n": len(keep), "mi": int(keep[Y].sum())})
    out = pd.DataFrame(rows)
    out["mi_pct"] = 100 * out["mi"] / out["n"]
    out["share_of_start_pct"] = 100 * out["n"] / out["n"].iloc[0]
    return out


def missing_within_module(df: pd.DataFrame) -> pd.Series:
    """% without an answer per feature, among people who answered at least one module question."""
    module = [f for f in ("SDHSTRE1", "SDLONELY", "EMTSUPRT", "LSATISFY", "SDHBILLS") if f in df]
    asked = df[df[module].notna().any(axis=1)]
    return (100 * asked[[f for f in ALL_FEATURES if f in df]].isna().mean()).sort_values(ascending=False)


def kept_vs_dropped(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Simple profile of the people kept by the complete-answer rule and of those dropped."""
    kept = df[cols].notna().all(axis=1)
    summary = {
        "respondents": lambda g: float(len(g)),
        "heart attack (%)": lambda g: 100 * g[Y].mean(),
        "women (%)": lambda g: 100 * g["is_female"].mean(),
        "aged 65+ (%)": lambda g: 100 * (g["_AGEG5YR"].dropna() >= features.AGE_65_PLUS_BAND).mean(),
        "college graduate (%)": lambda g: 100 * (g["EDUCA"].dropna() == 6).mean(),
        "depression (%)": lambda g: 100 * g["ADDEPEV3"].mean(),
    }
    return pd.DataFrame({name: {k: f(g) for k, f in summary.items()}
                         for name, g in (("kept", df[kept]), ("dropped", df[~kept]))})


def age_band(df: pd.DataFrame) -> pd.Series:
    return pd.cut(df["_AGEG5YR"], bins=AGE_EDGES, labels=AGE_LABELS)


def rate_by_age(df: pd.DataFrame, col: str) -> pd.DataFrame:
    """Heart attack rate (%) with Wilson 95% CI per age band and level of ``col``."""
    rows = []
    for (band, level), g in df.dropna(subset=[col]).groupby([age_band(df), col], observed=True):
        k, n = int(g[Y].sum()), len(g)
        lo, hi = evaluation.wilson_ci(k, n)
        rows.append({"age": band, "level": level, "n": n, "mi": k, "pct": 100 * k / n, "lo": 100 * lo, "hi": 100 * hi})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Models and comparisons
# --------------------------------------------------------------------------- #
def make_model(kind: str, cols: list[str], y: np.ndarray):
    """Phase 3 models: XGBoost with its tuned parameters, or logistic regression; both class-weighted."""
    if kind == "lr":
        return modeling.build_pipeline("lr", cols)
    params = json.loads(modeling.params_path("xgb").read_text())["params"]
    return modeling.build_pipeline("xgb", cols, params, modeling.balanced_pos_weight(y))


def oof(df: pd.DataFrame, sets: dict[str, list[str]], kind: str = "xgb") -> dict[str, np.ndarray]:
    """5-fold out-of-fold probabilities of every feature set, on the same rows and folds."""
    y = df[Y].to_numpy()
    out = {}
    for name, cols in sets.items():
        p = np.full(len(df), np.nan)
        for tr, va in modeling.cv_splitter().split(df, y):
            m = make_model(kind, cols, y[tr]).fit(df[cols].iloc[tr], y[tr])
            p[va] = m.predict_proba(df[cols].iloc[va])[:, 1]
        out[name] = p
    return out


def fit_predict(train: pd.DataFrame, test: pd.DataFrame, sets: dict[str, list[str]], kind: str = "xgb") -> dict[str, np.ndarray]:
    """Fit every feature set on ``train`` and return its probabilities on ``test``."""
    y = train[Y].to_numpy()
    return {name: make_model(kind, cols, y).fit(train[cols], y).predict_proba(test[cols])[:, 1]
            for name, cols in sets.items()}


def scores(y: np.ndarray, probas: dict[str, np.ndarray], boot: pd.DataFrame) -> pd.DataFrame:
    """ROC AUC and PR AUC with bootstrap 95% CIs."""
    out = pd.DataFrame({k: {"roc_auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p)}
                        for k, p in probas.items()}).T
    for m in ("roc_auc", "pr_auc"):
        out[[f"{m}_lo", f"{m}_hi"]] = evaluation.bootstrap_cis(boot, m).loc[out.index, ["lo", "hi"]].to_numpy()
    return out


def compare(y: np.ndarray, probas: dict[str, np.ndarray], pairs: list[tuple[str, str]],
            n_boot: int = evaluation.N_BOOT) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Scores of all models and paired differences ``a - b`` (same bootstrap resamples)."""
    boot = evaluation.paired_bootstrap_fast(y, probas, n_boot)
    s = scores(y, probas, boot)
    d = pd.DataFrame([evaluation.paired_delta(boot, a, b, m, s.loc[a, m] - s.loc[b, m])
                      for a, b in pairs for m in ("pr_auc", "roc_auc")])
    d["relative_pct"] = [100 * r.delta / s.loc[r.reference, r.metric] for r in d.itertuples()]
    return s, d


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def forced_weight(y: np.ndarray, clinical: np.ndarray, psychosocial: np.ndarray,
                  weights: np.ndarray = np.linspace(0, 1, 21)) -> pd.DataFrame:
    """Mix two separate models: ``(1 - w) * clinical + w * psychosocial`` on the log-odds scale."""
    a, b = _logit(clinical), _logit(psychosocial)
    return pd.DataFrame([{"weight": w, "roc_auc": roc_auc_score(y, (1 - w) * a + w * b),
                          "pr_auc": average_precision_score(y, (1 - w) * a + w * b)} for w in weights])


def by_group(y: np.ndarray, probas: dict[str, np.ndarray], groups: pd.Series, pair: tuple[str, str]) -> pd.DataFrame:
    """Paired difference of ``pair`` inside every level of ``groups``."""
    parts = []
    for level in groups.cat.categories:
        m = (groups == level).to_numpy()
        _, d = compare(y[m], {k: probas[k][m] for k in pair}, [pair])
        parts.append(d.assign(group=level, n=int(m.sum()), mi=int(y[m].sum())))
    return pd.concat(parts, ignore_index=True)
