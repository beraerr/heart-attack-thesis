"""Phase 7 helpers: which features the model uses, how the stress association shrinks when other
information is taken into account, one combined burden score, and results in counts of people."""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
import xgboost as xgb

from src import config, psychosocial as ps

Y = ps.Y
NOMINAL = ("_SMOKER3", "ECIGNOW2", "bp_treated", "chol_status", "EMPLOY1", "MARITAL", "RENTHOM1", "_AGEG5YR",
           "diabetes_status")
LIFESTYLE = ["_SMOKER3", "ECIGNOW2", "DRNKANY6", "_RFBING6", "_TOTINDA", "_BMI5"]
DISEASES = ["CVDSTRK3", "diabetes_status", "bp_treated", "chol_status", "ASTHMA3", "CHCCOPD3", "CHCKDNY2",
            "HAVARTH4", "CHCSCNC1", "CHCOCNC1"]
CONDITION = ["GENHLTH", "PHYSHLTH", "DIFFWALK", "DIFFDRES", "DEAF", "BLIND"]
STEPS: dict[str, list[str]] = {  # each step keeps everything of the steps before it
    "age and sex": ps.BLOCKS["base"],
    "+ income, education, work, home": ps.BLOCKS["position"],
    "+ lifestyle": LIFESTYLE,
    "+ diseases": DISEASES,
    "+ general condition": CONDITION,
}
if set(LIFESTYLE + DISEASES + CONDITION) != set(ps.BLOCKS["clinical"]):
    raise ValueError("The steps do not cover the clinical block exactly")

# Yes/no version of every psychosocial difficulty (1 = difficulty present).
DIFFICULTIES = {
    "Always or usually stressed": lambda d: d["SDHSTRE1"] <= 2,
    "14+ days of poor mental health": lambda d: d["MENTHLTH"] >= 14,
    "Depression diagnosis": lambda d: d["ADDEPEV3"] == 1,
    "Always or usually lonely": lambda d: d["SDLONELY"] <= 2,
    "Rarely or never gets support": lambda d: d["EMTSUPRT"] >= 4,
    "Dissatisfied with life": lambda d: d["LSATISFY"] >= 3,
    "Could not pay bills": lambda d: d["SDHBILLS"] == 1,
    "Utility shut-off threat": lambda d: d["SDHUTILS"] == 1,
    "Food ran out": lambda d: d["SDHFOOD1"] <= 3,
    "Received food stamps": lambda d: d["FOODSTMP"] == 1,
    "Lost job or hours": lambda d: d["SDHEMPLY"] == 1,
    "No reliable transport": lambda d: d["SDHTRNSP"] == 1,
    "Could not afford a doctor": lambda d: d["MEDCOST1"] == 1,
}


def difficulties(df: pd.DataFrame) -> pd.DataFrame:
    """0/1 table of the 13 difficulties; ``df`` must hold complete answers."""
    return pd.DataFrame({k: f(df).astype("float32") for k, f in DIFFICULTIES.items()}, index=df.index)


def odds_ratio_steps(df: pd.DataFrame, exposures: pd.DataFrame, steps: dict[str, list[str]] = STEPS) -> pd.DataFrame:
    """Odds ratio (95% CI) of each 0/1 exposure alone, after each adjustment step of a logistic regression.

    Exposures enter one at a time. Unweighted people, no class weights; every step uses the same people.
    """
    y, rows = df[Y].to_numpy(), []
    for name in exposures:
        used: list[str] = []
        for step, cols in steps.items():
            used += cols
            cat = [c for c in used if c in NOMINAL]
            X = pd.get_dummies(df[used], columns=cat, drop_first=True, dtype=float).astype(float)
            X.insert(0, "exposure", exposures[name].astype(float))
            res = sm.Logit(y, sm.add_constant(X)).fit(disp=0, maxiter=100)
            if not res.mle_retvals["converged"]:
                raise RuntimeError(f"No convergence: {name}, {step}")
            lo, hi = np.exp(res.conf_int().loc["exposure"])
            rows.append({"exposure": name, "adjusted_for": step, "odds_ratio": np.exp(res.params["exposure"]), "lo": lo, "hi": hi,
                         "n_exposed": int(exposures[name].sum()), "mi_exposed": int(y[exposures[name] == 1].sum())})
    return pd.DataFrame(rows)


def block_of(feature: str) -> str:
    return next(b for b, cols in ps.BLOCKS.items() if feature in cols)


def importance(train: pd.DataFrame, data: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Mean |SHAP| of the tuned XGBoost fitted on ``train``, measured on ``data`` (log-odds scale)."""
    clf = ps.make_model("xgb", cols, train[Y].to_numpy()).fit(train[cols], train[Y].to_numpy()).named_steps["clf"]
    contrib = clf.get_booster().predict(xgb.DMatrix(data[cols]), pred_contribs=True)[:, :-1]
    s = pd.Series(np.abs(contrib).mean(axis=0), index=cols).sort_values(ascending=False)
    return pd.DataFrame({"rank": np.arange(1, len(s) + 1), "feature": s.index, "label": [config.feature_label(f) for f in s.index],
                         "block": [block_of(f) for f in s.index], "share_pct": (100 * s / s.sum()).to_numpy()})


def found_in_top(y: np.ndarray, probas: dict[str, np.ndarray], share: float = 0.10) -> pd.DataFrame:
    """If only the ``share`` of people with the highest scores is flagged: heart attacks found and hit rate."""
    k, rows = int(round(share * len(y))), []
    for name, p in probas.items():
        hit = int(y[np.argsort(-p, kind="stable")[:k]].sum())
        rows.append({"model": name, "flagged": k, "found": hit, "all_heart_attacks": int(y.sum()),
                     "found_pct": 100 * hit / y.sum(), "flagged_with_heart_attack_pct": 100 * hit / k})
    chance = k * y.mean()
    rows.append({"model": "random choice", "flagged": k, "found": round(chance), "all_heart_attacks": int(y.sum()),
                 "found_pct": 100 * share, "flagged_with_heart_attack_pct": 100 * y.mean()})
    return pd.DataFrame(rows)
