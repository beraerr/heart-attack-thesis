"""Feature utilities: code validation and target construction (Phase 1), cleaning,
derived features, train/test split and missingness helpers (Phase 2)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src import config

MAX_SHOWN = 20  # maximum number of unexpected values listed per variable


def _is_expected(values: np.ndarray, rules: dict) -> np.ndarray:
    """Boolean mask: which of ``values`` are valid, zero or missing codes."""
    allowed = set(rules["zero_codes"]) | set(rules["missing_codes"])
    valid = rules["valid"]
    ok = np.isin(values, list(allowed)) if allowed else np.zeros(values.shape, dtype=bool)
    if isinstance(valid, tuple):
        lo, hi = valid
        ok |= (values >= lo) & (values <= hi) & (values == np.round(values))
    elif valid is not None:
        ok |= np.isin(values, list(valid))
    return ok


def validate_codes(df: pd.DataFrame, year: int) -> pd.DataFrame:
    """Compare observed raw codes with the catalogue.

    For every catalogue column present in ``df`` and having a declared domain
    (the weight has none and is skipped) the distinct non-null values are
    compared with valid ∪ zero ∪ missing codes of its family / ``valid_override``.
    Values listed in ``config.KNOWN_ANOMALIES`` for ``(name, year)`` are removed
    from the unexpected set and reported in ``known_values`` instead.

    Returns:
        DataFrame with columns ``name, year, family, unexpected_values``
        (sorted list, at most 20 shown), ``n_unexpected_rows`` and
        ``known_values`` (known anomalous values actually observed; empty list
        otherwise).
    """
    rows: list[dict] = []
    for spec in config.CATALOGUE:
        if spec.name not in df.columns:
            continue
        rules = config.codes_for(spec)
        if rules["valid"] is None:
            continue  # no declared domain -> nothing to validate
        col = df[spec.name].dropna().to_numpy(dtype="float64")
        values, counts = np.unique(col, return_counts=True)
        known_codes = config.KNOWN_ANOMALIES.get((spec.name, year), {})
        is_known = np.isin(values, list(known_codes)) if known_codes else np.zeros(values.shape, bool)
        bad = ~_is_expected(values, rules) & ~is_known
        shown = [float(v) if v != int(v) else int(v) for v in values[bad][:MAX_SHOWN]]
        known_seen = [int(v) for v in values[is_known & ~_is_expected(values, rules)]]
        rows.append(
            {
                "name": spec.name,
                "year": year,
                "family": spec.family,
                "unexpected_values": shown,
                "n_unexpected_rows": int(counts[bad].sum()),
                "known_values": known_seen,
            }
        )
    return pd.DataFrame(
        rows,
        columns=["name", "year", "family", "unexpected_values", "n_unexpected_rows", "known_values"],
    )


def make_target(series: pd.Series) -> pd.Series:
    """Binary target from raw ``CVDINFR4`` (spec section 0).

    1 (Yes) -> 1, 2 (No) -> 0, 7 / 9 / blank -> NaN (rows are dropped later).
    Any other code raises, so a coding change cannot pass silently.
    """
    unknown = sorted(set(series.dropna().unique()) - {1, 2, 7, 9})
    if unknown:
        raise ValueError(f"Unexpected codes in {series.name or 'target'}: {unknown[:MAX_SHOWN]}")
    out = pd.Series(np.nan, index=series.index, dtype="float32", name=series.name)
    out[series == 1] = 1.0
    out[series == 2] = 0.0
    return out


def target_counts(series: pd.Series, year: int) -> dict[str, int]:
    """Counts of the raw target codes (1, 2, 7, 9, blank) plus rows kept / dropped."""
    n_yes, n_no = int((series == 1).sum()), int((series == 2).sum())
    n_7, n_9, n_blank = int((series == 7).sum()), int((series == 9).sum()), int(series.isna().sum())
    if n_yes + n_no + n_7 + n_9 + n_blank != len(series):
        raise ValueError(f"CVDINFR4 {year}: unexpected codes present; run make_target first")
    return {
        "year": year, "n_rows": len(series), "n_yes_1": n_yes, "n_no_2": n_no,
        "n_dont_know_7": n_7, "n_refused_9": n_9, "n_blank": n_blank,
        "n_dropped": n_7 + n_9 + n_blank, "n_used": n_yes + n_no,
    }


def missing_mask(series: pd.Series, spec: config.VarSpec) -> pd.Series:
    """True where a raw value counts as missing: blank or a family missing code."""
    codes = list(config.codes_for(spec)["missing_codes"])
    return series.isna() | series.isin(codes)


def availability_matrix(frames: dict[int, pd.DataFrame]) -> pd.DataFrame:
    """Presence and % missing of every catalogue variable, per year.

    ``frames`` maps year -> raw frame from :func:`src.data.load_raw`. A value is
    missing if it is blank or one of the variable's missing codes (via the
    catalogue). The percentage is over all rows of that year (before any row
    drop) and is NaN for variables that are absent in that year.
    """
    rows: list[dict] = []
    for spec in config.CATALOGUE:
        row: dict = {"name": spec.name, "role": spec.role, "tier": spec.tier, "group": spec.group}
        for year, df in frames.items():
            present = spec.name in df.columns
            row[f"present_{year}"] = present
            row[f"pct_missing_{year}"] = (
                100.0 * float(missing_mask(df[spec.name], spec).mean()) if present else np.nan
            )
        rows.append(row)
    return pd.DataFrame(rows)


def sdoh_coverage(df: pd.DataFrame, year: int) -> pd.DataFrame:
    """Share of respondents per ``_STATE`` with >= 1 non-missing SDOH answer.

    SDOH variables are the catalogue's ``group == "sdoh"`` columns present in
    ``df`` (so 2024 uses one variable fewer, ``SDHSTRE1`` is absent there).
    Special codes (7/9) count as missing.
    """
    names = [n for n in config.get_vars(group="sdoh") if n in df.columns]
    if not names:
        raise ValueError(f"No SDOH columns found for {year}")
    answered = pd.concat(
        [~missing_mask(df[n], config.CATALOGUE_BY_NAME[n]) for n in names], axis=1
    ).any(axis=1)
    grouped = answered.groupby(df[config.STATE_COL]).agg(["sum", "size"])
    out = pd.DataFrame(
        {
            "year": year,
            "state_fips": grouped.index.astype(int),
            "state": [config.STATE_ABBR.get(int(s), str(int(s))) for s in grouped.index],
            "n_respondents": grouped["size"].to_numpy(),
            "n_sdoh_answered": grouped["sum"].to_numpy().astype(int),
        }
    )
    out["pct_sdoh_answered"] = 100.0 * out["n_sdoh_answered"] / out["n_respondents"]
    return out.reset_index(drop=True)


def common_features(avail: pd.DataFrame, max_missing_pct: float = 50.0) -> tuple[list[str], pd.DataFrame]:
    """COMMON tier: COMBINED features present in all years with < ``max_missing_pct`` % missing.

    ``avail`` comes from :func:`availability_matrix`. Returns the kept feature
    names (catalogue order) and a frame ``name, reason`` for the dropped ones.
    """
    years = sorted(int(c.split("_")[1]) for c in avail.columns if c.startswith("present_"))
    kept: list[str] = []
    dropped: list[dict] = []
    for _, r in avail[avail["role"] == "feature"].iterrows():
        reasons: list[str] = []
        for y in years:
            if not r[f"present_{y}"]:
                reasons.append(f"absent in {y}")
            elif r[f"pct_missing_{y}"] >= max_missing_pct:
                reasons.append(f"{r[f'pct_missing_{y}']:.1f}% missing in {y}")
        if reasons:
            dropped.append({"name": r["name"], "reason": "; ".join(reasons)})
        else:
            kept.append(r["name"])
    return kept, pd.DataFrame(dropped, columns=["name", "reason"])


# --------------------------------------------------------------------------- #
# Phase 2: cleaning (spec 5.1)
# --------------------------------------------------------------------------- #
BMI_MIN, BMI_MAX = 12.0, 80.0  # plausible BMI range; values outside become NaN
CHECKUP_NEVER_RAW, CHECKUP_NEVER_RECODED = 8.0, 5.0  # "never" sorts after "5+ years"
_STATUS_MAP = {1.0: 2.0, 2.0: 0.0, 3.0: 0.0, 4.0: 1.0}  # DIABETE4 / BPHIGH6 -> ordinal status
AGE_65_PLUS_BAND = 10  # _AGEG5YR band 10 = 65-69 years


def _decode_column(s: pd.Series, spec: config.VarSpec) -> pd.Series:
    """Decode one raw column through its catalogue family (missing -> NaN, 88 -> 0, transform)."""
    rules = config.codes_for(spec)
    out = s.astype("float32")
    out = out.mask(out.isin(list(rules["missing_codes"])))  # 7/9/77/99/14 -> NaN
    if rules["zero_codes"]:
        out = out.mask(out.isin(list(rules["zero_codes"])), 0.0)  # 88 -> 0
    transform = rules["transform"]
    if transform == "yn":
        out = out.map({1.0: 1.0, 2.0: 0.0})
    elif transform == "yn_calc":  # calculated "risk" variables: 2 = risk present
        out = out.map({1.0: 0.0, 2.0: 1.0})
    elif transform == "div100":
        out = out / 100.0
    return out.astype("float32")


def _status(s: pd.Series) -> pd.Series:
    """DIABETE4 / BPHIGH6 codes -> 0 (no or pregnancy only), 1 (pre/borderline), 2 (yes)."""
    return s.map(_STATUS_MAP).astype("float32")


def _treatment_category(condition: pd.Series, treated: pd.Series) -> pd.Series:
    """0 = no condition, 1 = condition untreated, 2 = condition treated (NaN if unknowable).

    ``condition``: 1 / 0 / NaN; ``treated``: 1 / 0 / NaN (NaN when the question was skipped).
    """
    out = pd.Series(np.nan, index=condition.index, dtype="float32")
    out[condition == 0] = 0.0
    out[(condition == 1) & (treated == 0)] = 1.0
    out[treated == 1] = 2.0  # taking medication always means "treated"
    return out


def _derive(d: pd.DataFrame) -> dict[str, pd.Series]:
    """Row-wise derived columns from the decoded frame ``d``; only those whose sources exist."""
    out: dict[str, pd.Series] = {}
    have = set(d.columns)

    def ok(name: str) -> bool:
        return set(config.DERIVED_BY_NAME[name].sources) <= have

    if ok("is_female"):
        out["is_female"] = d["_SEX"].map({2.0: 1.0, 1.0: 0.0}).astype("float32")
    if ok("is_rural"):
        out["is_rural"] = d["_URBSTAT"].map({2.0: 1.0, 1.0: 0.0}).astype("float32")
    if ok("diabetes_status"):
        out["diabetes_status"] = _status(d["DIABETE4"])
    if ok("bp_status"):
        out["bp_status"] = _status(d["BPHIGH6"])
    if ok("bp_treated"):  # BPMEDS1 is asked only if BPHIGH6 == 1 (structural skip)
        hypertensive = (d["BPHIGH6"] == 1).astype("float32").where(d["BPHIGH6"].notna())
        # "no condition" (0) covers BPHIGH6 in {2, 3, 4}: borderline readings are not asked about medication
        out["bp_treated"] = _treatment_category(hypertensive, d["BPMEDS1"])
    if ok("chol_status"):
        out["chol_status"] = _treatment_category(d["TOLDHI3"], d["CHOLMED3"])
    if ok("n_comorbidities"):
        flags = d[list(config.N_COMORBIDITY_SOURCES)].copy()
        diabetes = _status(d["DIABETE4"])
        flags["DIABETE4"] = (diabetes == 2).astype("float32").where(diabetes.notna())
        # NaN only if no item was answered; otherwise the count of reported conditions.
        out["n_comorbidities"] = flags.sum(axis=1, min_count=1).astype("float32")
    if ok("poor_health_days"):
        out["poor_health_days"] = (d["PHYSHLTH"] + d["MENTHLTH"]).clip(upper=30).astype("float32")
    if ok("any_functional_limitation"):
        f = d[list(config.FUNCTIONAL_SOURCES)]
        res = pd.Series(np.nan, index=d.index, dtype="float32")
        any_yes = (f == 1).any(axis=1)
        res[any_yes] = 1.0  # one reported limitation settles it, whatever else is missing
        res[~any_yes & f.notna().all(axis=1)] = 0.0
        out["any_functional_limitation"] = res
    sdoh = [s for s in config.SDOH_SOURCES if s in have]  # 2024 lacks SDHSTRE1
    if sdoh:
        out["sdoh_module"] = d[sdoh].notna().any(axis=1).astype("int8")
    return out


def clean_with_report(df: pd.DataFrame, year: int) -> tuple[pd.DataFrame, dict]:
    """Clean one raw year (output of :func:`src.data.load_raw`) and report what was changed.

    Steps: validate raw codes against the catalogue (fail on anything unexpected);
    drop rows without a target; decode every catalogue column through its family;
    BMI outside 12-80 -> NaN; ``CHECKUP1`` 8 (never) -> 5; recodes and derived
    features from :data:`config.DERIVED`; raw columns superseded by a recode are
    removed. Columns that do not exist in ``year`` (e.g. the 2023-only blood-pressure
    and cholesterol items) are skipped, so 2023 and 2024 use the same code path.
    The original row index is preserved.

    Returns:
        (cleaned frame, report dict of rows dropped / values changed per rule).
    """
    if config.TARGET not in df.columns:
        raise ValueError(f"Raw frame for {year} has no {config.TARGET} column")
    if "YEAR" in df.columns and not (df["YEAR"] == year).all():
        raise ValueError(f"Frame passed to clean() contains rows outside year {year}")
    check = validate_codes(df, year)
    bad = check[check["n_unexpected_rows"] > 0]
    if len(bad):
        raise ValueError(f"Unexpected raw codes in {year}; fix the catalogue first:\n{bad.to_string(index=False)}")

    report: dict = {"year": year, "rows_in": len(df)}
    tcounts = target_counts(df[config.TARGET], year)
    report.update(
        drop_target_dont_know_7=tcounts["n_dont_know_7"], drop_target_refused_9=tcounts["n_refused_9"],
        drop_target_blank=tcounts["n_blank"], rows_dropped_target=tcounts["n_dropped"],
    )
    target = make_target(df[config.TARGET])
    kept = df.loc[target.notna()]

    decoded = {
        spec.name: _decode_column(kept[spec.name], spec)
        for spec in config.CATALOGUE if spec.name in kept.columns
    }
    d = pd.DataFrame(decoded, index=kept.index)
    d[config.TARGET] = target.loc[kept.index]

    # --- outlier rule: BMI outside 12-80 -> NaN ---------------------------------
    bmi = d["_BMI5"]
    low, high = bmi < BMI_MIN, bmi > BMI_MAX
    report.update(bmi_set_nan_below_12=int(low.sum()), bmi_set_nan_above_80=int(high.sum()))
    d["_BMI5"] = bmi.mask(low | high)

    # --- CHECKUP1: 8 (never) -> 5, so the scale is ordered by time since checkup -
    never = d["CHECKUP1"] == CHECKUP_NEVER_RAW
    report["checkup_never_recoded_8_to_5"] = int(never.sum())
    d["CHECKUP1"] = d["CHECKUP1"].mask(never, CHECKUP_NEVER_RECODED)

    # --- CHILDREN: a stray 0 is treated like 88 (-> 0); it is already 0 after decoding
    report["children_stray_zero_to_0"] = int((kept["CHILDREN"] == 0).sum())

    # --- recodes and derived columns -------------------------------------------
    derived = _derive(d)
    report["derived_created"] = sorted(derived)
    report["derived_skipped_missing_sources"] = sorted(
        x.name for x in config.DERIVED if x.name not in derived
    )
    superseded = {r for x in config.DERIVED if x.name in derived for r in x.replaces}
    d = d.drop(columns=[c for c in superseded if c in d.columns])
    for name, col in derived.items():
        d[name] = col

    # --- column order: YEAR, target, weight, audit, forbidden/leakage, features -
    order = (
        config.get_vars(role="target") + config.get_vars(role="weight")
        + config.get_vars(role="audit")
        + [x.name for x in config.DERIVED if x.role == "audit"]
        + config.get_vars(role="forbidden") + config.get_vars(role="leakage_demo")
        + [n for n in config.get_vars(role="feature") if n in d.columns]
        + [x.name for x in config.DERIVED if x.role == "feature" and x.name in d.columns]
    )
    order = [c for c in dict.fromkeys(order) if c in d.columns]
    out = d[order].copy()
    out.insert(0, "YEAR", np.int16(year))
    report.update(rows_out=len(out), n_columns_out=out.shape[1])
    return out, report


def clean(df: pd.DataFrame, year: int) -> pd.DataFrame:
    """Clean one raw BRFSS year (spec 5.1); see :func:`clean_with_report` for the rules."""
    return clean_with_report(df, year)[0]


def make_split(df: pd.DataFrame, test_size: float = 0.2) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stratified train/test split of the cleaned 2023 frame (spec 5.3, seed 42).

    The split is on the target only; nothing is fitted. The original row index is kept.
    """
    train, test = train_test_split(
        df, test_size=test_size, stratify=df[config.TARGET], random_state=config.RANDOM_STATE
    )
    return train.sort_index(), test.sort_index()


# --------------------------------------------------------------------------- #
# Phase 2: descriptive helpers (applied to the training set only)
# --------------------------------------------------------------------------- #
def missing_by_class(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Missing rate (%) of each column overall and within each target class.

    ``diff_pp`` = positives minus negatives in percentage points; ``ratio`` is the
    quotient (NaN if the negative-class rate is zero). Sorted by overall missingness.
    """
    pos = df[config.TARGET] == 1
    miss = df[cols].isna()
    out = pd.DataFrame(
        {
            "feature": cols,
            "missing_kind": [config.missing_kind(c) for c in cols],
            "pct_missing": 100 * miss.mean().to_numpy(),
            "pct_missing_pos": 100 * miss[pos].mean().to_numpy(),
            "pct_missing_neg": 100 * miss[~pos].mean().to_numpy(),
        }
    )
    out["diff_pp"] = out["pct_missing_pos"] - out["pct_missing_neg"]
    out["ratio"] = out["pct_missing_pos"] / out["pct_missing_neg"].replace(0, np.nan)
    return out.sort_values("pct_missing", ascending=False).reset_index(drop=True)


def sdoh_missing_split(df: pd.DataFrame) -> pd.DataFrame:
    """Split SDOH missingness into structural and item non-response (% of all rows).

    Structural = the respondent answered no SDOH item at all (``sdoh_module == 0``, the
    module was not asked in their state). Item non-response = missing although the
    respondent answered other SDOH items. ``structural + item = total`` per variable.
    """
    names = [n for n in config.SDOH_SOURCES if n in df.columns]
    in_module = df["sdoh_module"] == 1
    rows = []
    for n in names:
        miss = df[n].isna()
        rows.append(
            {
                "feature": n,
                "pct_missing_total": 100 * miss.mean(),
                "pct_structural": 100 * (miss & ~in_module).mean(),
                "pct_item_nonresponse": 100 * (miss & in_module).mean(),
                "item_nonresponse_within_module_pct": 100 * miss[in_module].mean(),
            }
        )
    return pd.DataFrame(rows)


def _prevalence(y: np.ndarray, w: np.ndarray | None) -> float:
    """(Weighted) mean of a 0/1 vector in percent."""
    return float(100 * np.average(y, weights=w))


def age_weighting_table(df: pd.DataFrame) -> pd.DataFrame:
    """Unweighted vs. survey-weighted age structure and MI prevalence (65+ vs under 65).

    Rows with unknown age are excluded from the age-specific rows (and from the share
    of 65+); the overall prevalence uses all rows. Weights are ``_LLCPWT``.
    """
    y_all, w_all = df[config.TARGET].to_numpy(), df[config.WEIGHT].to_numpy()
    known = df["_AGEG5YR"].notna()
    d = df[known]
    y, w = d[config.TARGET].to_numpy(), d[config.WEIGHT].to_numpy()
    old = (d["_AGEG5YR"] >= AGE_65_PLUS_BAND).to_numpy()
    rows = [
        ("n respondents (all)", float(len(df)), float(len(df))),
        ("n with known age", float(known.sum()), float(known.sum())),
        ("share aged 65+ (%)", _prevalence(old, None), _prevalence(old, w)),
        ("MI prevalence, aged 65+ (%)", _prevalence(y[old], None), _prevalence(y[old], w[old])),
        ("MI prevalence, under 65 (%)", _prevalence(y[~old], None), _prevalence(y[~old], w[~old])),
        ("MI prevalence, overall (%)", _prevalence(y_all, None), _prevalence(y_all, w_all)),
    ]
    return pd.DataFrame(rows, columns=["metric", "unweighted", "weighted"])
