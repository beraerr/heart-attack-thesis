"""Central configuration: paths, constants and the BRFSS variable catalogue.

The catalogue (``CATALOGUE``) is the single place where BRFSS special codes
(7/9 "don't know/refused", 88 "none", ...) are described. Every other module
and notebook must decode codes through the families defined here
(PROJECT_SPEC.md, sections 3.1-3.3). Codes were taken from the 2023 CDC
codebook (``docs/codebook/USCODE23_LLCP_021924.HTML``); the few variables that
exist only in the 2024 codebook are noted in their comments.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

# --------------------------------------------------------------------------- #
# Paths (directories are created on import)
# --------------------------------------------------------------------------- #
ROOT: Path = Path(__file__).resolve().parents[1]
DATA_RAW: Path = ROOT / "data" / "raw"
DATA_INTERIM: Path = ROOT / "data" / "interim"
DATA_PROCESSED: Path = ROOT / "data" / "processed"
FIG_DIR: Path = ROOT / "reports" / "figures"
TAB_DIR: Path = ROOT / "reports" / "tables"
MODEL_DIR: Path = ROOT / "models"
CODEBOOK_DIR: Path = ROOT / "docs" / "codebook"

for _d in (DATA_RAW, DATA_INTERIM, DATA_PROCESSED, FIG_DIR, TAB_DIR, MODEL_DIR, CODEBOOK_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------------------------------- #
# Global constants
# --------------------------------------------------------------------------- #
RANDOM_STATE: int = 42
YEARS: tuple[int, int] = (2023, 2024)
TARGET: str = "CVDINFR4"
WEIGHT: str = "_LLCPWT"
STATE_COL: str = "_STATE"

ROLES: frozenset[str] = frozenset(
    {"target", "feature", "forbidden", "leakage_demo", "weight", "audit"}
)
TIERS: frozenset[str] = frozenset({"DEMO", "CLINICAL", "SOCIAL"})
VTYPES: frozenset[str] = frozenset({"binary", "ordinal", "nominal", "numeric"})


# --------------------------------------------------------------------------- #
# Variable specification (spec 3.1 + one optional override field)
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class VarSpec:
    """Metadata for one BRFSS column."""

    name: str  # exact XPT column name, e.g. "_AGEG5YR"
    role: str  # "target" | "feature" | "forbidden" | "leakage_demo" | "weight" | "audit"
    tier: str | None  # "DEMO" | "CLINICAL" | "SOCIAL" | None
    group: str  # e.g. "comorbidity", "ses", "access", "lifestyle", "sdoh"
    vtype: str  # "binary" | "ordinal" | "nominal" | "numeric"
    family: str  # coding family, see FAMILIES
    description: str
    # Per-variable valid codes; replaces the family default (needed for the
    # ORD_*/CALC_9 families, whose valid range differs per variable).
    valid_override: tuple[int, int] | frozenset[int] | None = None


@dataclass(frozen=True)
class DerivedSpec:
    """Metadata for a column created by ``features.clean`` (not read from the XPT file).

    ``sources`` are catalogue names (2023 naming) the column is computed from; it
    exists in a year only if all of them do. ``replaces`` lists raw catalogue
    features that are dropped from the cleaned frame because this column supersedes
    them (recodes such as ``DIABETE4`` -> ``diabetes_status``).
    """

    name: str
    role: str  # "feature" | "audit"
    tier: str | None  # tier of the sources; None for audit columns
    group: str
    vtype: str
    sources: tuple[str, ...]
    replaces: tuple[str, ...]
    description: str


# --------------------------------------------------------------------------- #
# Coding families (spec 3.2)
# --------------------------------------------------------------------------- #
# "valid": set of codes or inclusive (lo, hi) range; None = taken from the
#          variable's ``valid_override`` (or unchecked for RAW).
# "zero_codes": codes that mean "zero" (e.g. 88 = "None" days).
# "missing_codes": codes that become NaN. Blank (NaN) is always missing.
# "transform": None | "div100" | "yn" (1->1, 2->0) | "yn_calc" (1->0, 2->1).
FAMILIES: dict[str, dict[str, Any]] = {
    "YN": {"valid": frozenset({1, 2}), "zero_codes": frozenset(),
           "missing_codes": frozenset({7, 9}), "transform": "yn"},
    "YN_CALC": {"valid": frozenset({1, 2}), "zero_codes": frozenset(),
                "missing_codes": frozenset({9}), "transform": "yn_calc"},
    "DAYS30": {"valid": (1, 30), "zero_codes": frozenset({88}),
               "missing_codes": frozenset({77, 99}), "transform": None},
    "ORD_7_9": {"valid": None, "zero_codes": frozenset(),
                "missing_codes": frozenset({7, 9}), "transform": None},
    "ORD_77_99": {"valid": None, "zero_codes": frozenset(),
                  "missing_codes": frozenset({77, 99}), "transform": None},
    "AGE5": {"valid": (1, 13), "zero_codes": frozenset(),
             "missing_codes": frozenset({14}), "transform": None},
    "BMI": {"valid": (1, 9999), "zero_codes": frozenset(),
            "missing_codes": frozenset(), "transform": "div100"},
    "COUNT88": {"valid": (1, 87), "zero_codes": frozenset({88}),
                "missing_codes": frozenset({99}), "transform": None},
    "CALC_9": {"valid": None, "zero_codes": frozenset(),
               "missing_codes": frozenset({9}), "transform": None},
    "RAW": {"valid": None, "zero_codes": frozenset(),
            "missing_codes": frozenset(), "transform": None},
}


# FIPS code -> postal abbreviation: union of the _STATE codes listed in the 2023
# and 2024 codebooks (2023 lacks KY=21 and PA=42; 2024 lacks TN=47).
STATE_ABBR: dict[int, str] = {
    1: "AL", 2: "AK", 4: "AZ", 5: "AR", 6: "CA", 8: "CO", 9: "CT", 10: "DE", 11: "DC",
    12: "FL", 13: "GA", 15: "HI", 16: "ID", 17: "IL", 18: "IN", 19: "IA", 20: "KS",
    21: "KY", 22: "LA", 23: "ME", 24: "MD", 25: "MA", 26: "MI", 27: "MN", 28: "MS",
    29: "MO", 30: "MT", 31: "NE", 32: "NV", 33: "NH", 34: "NJ", 35: "NM", 36: "NY",
    37: "NC", 38: "ND", 39: "OH", 40: "OK", 41: "OR", 42: "PA", 44: "RI", 45: "SC",
    46: "SD", 47: "TN", 48: "TX", 49: "UT", 50: "VT", 51: "VA", 53: "WA", 54: "WV",
    55: "WI", 56: "WY", 66: "GU", 72: "PR", 78: "VI",
}

# Raw values that are observed in the data but absent from the codebook, keyed by
# (variable, year). They are reported separately by validate_codes, not as errors.
KNOWN_ANOMALIES: dict[tuple[str, int], dict[int, str]] = {
    ("CHILDREN", 2024): {0: "stray 0; treated like 88 -> 0 in Phase 2"},
}


def _yn(name: str, role: str, tier: str | None, group: str, desc: str) -> VarSpec:
    """Shorthand for a standard 1=Yes / 2=No / 7,9=missing variable."""
    return VarSpec(name, role, tier, group, "binary", "YN", desc)


# --------------------------------------------------------------------------- #
# Catalogue (spec 3.3)
# --------------------------------------------------------------------------- #
CATALOGUE: list[VarSpec] = [
    # ---- Target / special roles -------------------------------------------
    _yn("CVDINFR4", "target", None, "target",
        "Ever told you had a heart attack (myocardial infarction); 1=Yes, 2=No."),
    _yn("_MICHD", "forbidden", None, "forbidden",
        "Calculated CHD or MI ever (CVDINFR4=1 OR CVDCRHD4=1); contains the target, never a feature."),
    _yn("CVDCRHD4", "leakage_demo", None, "leakage",
        "Ever told angina or coronary heart disease; used only in the labelled leakage demo."),
    VarSpec("_LLCPWT", "weight", None, "weight", "numeric", "RAW",
            "Final survey weight, land-line and cell-phone (raking-derived)."),
    VarSpec("_STATE", "audit", None, "audit", "nominal", "RAW",
            "State FIPS code (see STATE_ABBR); audit only.",
            valid_override=frozenset(STATE_ABBR)),
    VarSpec("_RACE", "audit", None, "audit", "nominal", "CALC_9",
            "Race/ethnicity groups 1-8; 9=don't know/refused; fairness audit only, not a feature.",
            valid_override=(1, 8)),

    # ---- DEMO -------------------------------------------------------------
    VarSpec("_AGEG5YR", "feature", "DEMO", "demo", "ordinal", "AGE5",
            "Age in 5-year bands: 1=18-24 ... 13=80+; 14=don't know/refused/missing."),
    VarSpec("_SEX", "feature", "DEMO", "demo", "binary", "RAW",
            "Calculated sex: 1=Male, 2=Female (no missing codes).",
            valid_override=frozenset({1, 2})),

    # ---- CLINICAL: health status ------------------------------------------
    VarSpec("GENHLTH", "feature", "CLINICAL", "health_status", "ordinal", "ORD_7_9",
            "Self-rated general health: 1=Excellent ... 5=Poor.",
            valid_override=(1, 5)),
    VarSpec("PHYSHLTH", "feature", "CLINICAL", "health_status", "numeric", "DAYS30",
            "Days physical health not good in the past 30 days (88=none -> 0)."),
    VarSpec("MENTHLTH", "feature", "CLINICAL", "health_status", "numeric", "DAYS30",
            "Days mental health not good in the past 30 days (88=none -> 0)."),

    # ---- CLINICAL: comorbidities ------------------------------------------
    _yn("CVDSTRK3", "feature", "CLINICAL", "comorbidity", "Ever told you had a stroke."),
    VarSpec("DIABETE4", "feature", "CLINICAL", "comorbidity", "nominal", "ORD_7_9",
            "Ever told diabetes: 1=Yes, 2=only during pregnancy, 3=No, 4=pre/borderline diabetes.",
            valid_override=(1, 4)),
    VarSpec("BPHIGH6", "feature", "CLINICAL", "comorbidity", "nominal", "ORD_7_9",
            "Ever told high blood pressure: 1=Yes, 2=only during pregnancy, 3=No, 4=borderline; absent in 2024.",
            valid_override=(1, 4)),
    _yn("BPMEDS1", "feature", "CLINICAL", "comorbidity",
        "Currently taking blood-pressure medication; asked only if BPHIGH6=1 (structural NaN); absent in 2024."),
    _yn("TOLDHI3", "feature", "CLINICAL", "comorbidity",
        "Ever told cholesterol is high; asked only if cholesterol was ever checked; absent in 2024."),
    _yn("CHOLMED3", "feature", "CLINICAL", "comorbidity",
        "Currently taking cholesterol medication; asked only if cholesterol was ever checked; absent in 2024."),
    _yn("ASTHMA3", "feature", "CLINICAL", "comorbidity", "Ever told you had asthma."),
    _yn("CHCCOPD3", "feature", "CLINICAL", "comorbidity",
        "Ever told COPD, emphysema or chronic bronchitis."),
    _yn("CHCKDNY2", "feature", "CLINICAL", "comorbidity", "Ever told you had kidney disease."),
    _yn("HAVARTH4", "feature", "CLINICAL", "comorbidity",
        "Ever told arthritis, rheumatoid arthritis, gout, lupus or fibromyalgia."),
    _yn("ADDEPEV3", "feature", "CLINICAL", "comorbidity", "Ever told you had a depressive disorder."),
    _yn("CHCSCNC1", "feature", "CLINICAL", "comorbidity", "Ever told skin cancer (not melanoma)."),
    _yn("CHCOCNC1", "feature", "CLINICAL", "comorbidity", "Ever told melanoma or any other cancer."),

    # ---- CLINICAL: biometrics ---------------------------------------------
    VarSpec("_BMI5", "feature", "CLINICAL", "biometrics", "numeric", "BMI",
            "Body mass index with two implied decimals (divide by 100); blank=unknown."),

    # ---- CLINICAL: functional limitation ----------------------------------
    _yn("DIFFWALK", "feature", "CLINICAL", "functional", "Serious difficulty walking or climbing stairs."),
    _yn("DIFFDRES", "feature", "CLINICAL", "functional", "Difficulty dressing or bathing."),
    _yn("DIFFALON", "feature", "CLINICAL", "functional", "Difficulty doing errands alone."),
    _yn("DECIDE", "feature", "CLINICAL", "functional",
        "Serious difficulty concentrating, remembering or making decisions."),
    _yn("DEAF", "feature", "CLINICAL", "functional", "Deaf or serious difficulty hearing."),
    _yn("BLIND", "feature", "CLINICAL", "functional", "Blind or serious difficulty seeing."),

    # ---- CLINICAL: lifestyle ----------------------------------------------
    VarSpec("_SMOKER3", "feature", "CLINICAL", "lifestyle", "nominal", "CALC_9",
            "Smoking status: 1=every day, 2=some days, 3=former, 4=never; 9=unknown.",
            valid_override=(1, 4)),
    VarSpec("ECIGNOW2", "feature", "CLINICAL", "lifestyle", "nominal", "ORD_7_9",
            "E-cigarette use: 1=never, 2=every day, 3=some days, 4=not at all now. "
            "Renamed ECIGNOW3 in 2024 (see YEAR_RENAMES).",
            valid_override=(1, 4)),
    VarSpec("_RFBING6", "feature", "CLINICAL", "lifestyle", "binary", "YN_CALC",
            "Binge drinker (calculated): 1=No, 2=Yes -> recoded so 1=binge; 9=unknown."),
    _yn("DRNKANY6", "feature", "CLINICAL", "lifestyle", "Any alcoholic drink in the past 30 days."),
    VarSpec("_TOTINDA", "feature", "CLINICAL", "lifestyle", "binary", "YN_CALC",
            "Leisure-time physical activity (calculated): 1=active, 2=inactive -> recoded so 1=inactive; 9=unknown."),
    # ---- SOCIAL: socio-economic status ------------------------------------
    VarSpec("EDUCA", "feature", "SOCIAL", "ses", "ordinal", "CALC_9",
            "Education: 1=never/kindergarten ... 6=college graduate; 9=refused.",
            valid_override=(1, 6)),
    VarSpec("INCOME3", "feature", "SOCIAL", "ses", "ordinal", "ORD_77_99",
            "Household income band: 1=<$10k ... 11=$200k+; 77=don't know, 99=refused.",
            valid_override=(1, 11)),
    VarSpec("EMPLOY1", "feature", "SOCIAL", "ses", "nominal", "CALC_9",
            "Employment: 1=employed, 2=self-employed, 3/4=out of work, 5=homemaker, 6=student, 7=retired, 8=unable; 9=refused.",
            valid_override=(1, 8)),
    VarSpec("MARITAL", "feature", "SOCIAL", "ses", "nominal", "CALC_9",
            "Marital status: 1=married ... 6=unmarried couple; 9=refused.",
            valid_override=(1, 6)),
    VarSpec("RENTHOM1", "feature", "SOCIAL", "ses", "nominal", "ORD_7_9",
            "Home: 1=own, 2=rent, 3=other arrangement.",
            valid_override=(1, 3)),
    _yn("VETERAN3", "feature", "SOCIAL", "ses", "Ever served on active duty in the US Armed Forces."),
    VarSpec("CHILDREN", "feature", "SOCIAL", "ses", "numeric", "COUNT88",
            "Number of children under 18 in household (88=none -> 0; see KNOWN_ANOMALIES for 2024)."),
    VarSpec("_URBSTAT", "feature", "SOCIAL", "ses", "binary", "RAW",
            "Urban/rural county: 1=urban, 2=rural; blank=undefined.",
            valid_override=frozenset({1, 2})),

    # ---- SOCIAL: healthcare access ----------------------------------------
    VarSpec("_HLTHPL1", "feature", "SOCIAL", "access", "binary", "YN_CALC",
            "Any health insurance (calculated): 1=yes, 2=no -> recoded so 1=uninsured; 9=unknown. "
            "Renamed _HLTHPL2 in 2024 (see YEAR_RENAMES)."),
    VarSpec("PERSDOC3", "feature", "SOCIAL", "access", "nominal", "ORD_7_9",
            "Personal health-care provider: 1=yes only one, 2=more than one, 3=no.",
            valid_override=(1, 3)),
    _yn("MEDCOST1", "feature", "SOCIAL", "access", "Could not see a doctor because of cost in the past 12 months."),
    VarSpec("CHECKUP1", "feature", "SOCIAL", "access", "ordinal", "ORD_7_9",
            "Time since routine checkup: 1=<1y, 2=<2y, 3=<5y, 4=5y+, 8=never (8 sorts last, Phase 2 must reorder).",
            valid_override=frozenset({1, 2, 3, 4, 8})),

    # ---- SOCIAL: SDOH module (asked in a subset of states; ~48% blank) ----
    VarSpec("SDLONELY", "feature", "SOCIAL", "sdoh", "ordinal", "ORD_7_9",
            "How often do you feel lonely: 1=always ... 5=never.",
            valid_override=(1, 5)),
    _yn("SDHEMPLY", "feature", "SOCIAL", "sdoh", "Lost employment or had hours reduced in the past 12 months."),
    _yn("FOODSTMP", "feature", "SOCIAL", "sdoh", "Received food stamps (SNAP) in the past 12 months."),
    VarSpec("SDHFOOD1", "feature", "SOCIAL", "sdoh", "ordinal", "ORD_7_9",
            "Food ran out without money to buy more: 1=always ... 5=never.",
            valid_override=(1, 5)),
    _yn("SDHBILLS", "feature", "SOCIAL", "sdoh", "Could not pay mortgage, rent or utility bills in the past 12 months."),
    _yn("SDHUTILS", "feature", "SOCIAL", "sdoh", "Utility company threatened to shut off service in the past 12 months."),
    _yn("SDHTRNSP", "feature", "SOCIAL", "sdoh", "Lack of reliable transportation in the past 12 months."),
    VarSpec("SDHSTRE1", "feature", "SOCIAL", "sdoh", "ordinal", "ORD_7_9",
            "Stress frequency in the past 30 days: 1=always ... 5=never; absent in 2024.",
            valid_override=(1, 5)),
    VarSpec("LSATISFY", "feature", "SOCIAL", "sdoh", "ordinal", "ORD_7_9",
            "Life satisfaction: 1=very satisfied ... 4=very dissatisfied.",
            valid_override=(1, 4)),
    VarSpec("EMTSUPRT", "feature", "SOCIAL", "sdoh", "ordinal", "ORD_7_9",
            "Emotional support: 1=always ... 5=never.",
            valid_override=(1, 5)),
]

CATALOGUE_BY_NAME: dict[str, VarSpec] = {v.name: v for v in CATALOGUE}

# --------------------------------------------------------------------------- #
# Cross-year differences (verified by grepping both codebooks and XPT headers)
# --------------------------------------------------------------------------- #
# Catalogue names (2023 naming) that appear in neither that year's codebook
# nor its XPT file. Names that exist under a different 2024 name are NOT
# listed here but in YEAR_RENAMES.
CODEBOOK_MISSING: dict[int, list[str]] = {
    2023: [],
    2024: ["BPHIGH6", "BPMEDS1", "TOLDHI3", "CHOLMED3", "SDHSTRE1"],
}

# {year: {"<name in that year's XPT>": "<2023 name>"}}; applied right after reading.
YEAR_RENAMES: dict[int, dict[str, str]] = {
    2023: {},
    2024: {"ECIGNOW3": "ECIGNOW2", "_HLTHPL2": "_HLTHPL1"},
}


# --------------------------------------------------------------------------- #
# Derived columns (spec 5.1), created by features.clean
# --------------------------------------------------------------------------- #
# Comorbidities that exist in BOTH years, so n_comorbidities means the same thing
# in 2023 and 2024. Hypertension and high cholesterol are deliberately excluded
# (absent in 2024). ``diabetes_status == 2`` (diagnosed diabetes) is counted.
N_COMORBIDITY_SOURCES: tuple[str, ...] = (
    "CVDSTRK3", "DIABETE4", "ASTHMA3", "CHCCOPD3", "CHCKDNY2",
    "HAVARTH4", "ADDEPEV3", "CHCSCNC1", "CHCOCNC1",
)
FUNCTIONAL_SOURCES: tuple[str, ...] = tuple(
    v.name for v in CATALOGUE if v.group == "functional"
)
SDOH_SOURCES: tuple[str, ...] = tuple(v.name for v in CATALOGUE if v.group == "sdoh")

DERIVED: list[DerivedSpec] = [
    # ---- recodes: replace their raw source(s) -----------------------------
    DerivedSpec("is_female", "feature", "DEMO", "demo", "binary", ("_SEX",), ("_SEX",),
                "1 = female (_SEX 2), 0 = male."),
    DerivedSpec("diabetes_status", "feature", "CLINICAL", "comorbidity", "ordinal",
                ("DIABETE4",), ("DIABETE4",),
                "0 = no / pregnancy only, 1 = prediabetes, 2 = diabetes."),
    DerivedSpec("bp_status", "feature", "CLINICAL", "comorbidity", "ordinal",
                ("BPHIGH6",), ("BPHIGH6",),
                "0 = no / pregnancy only, 1 = borderline, 2 = told high blood pressure."),
    DerivedSpec("bp_treated", "feature", "CLINICAL", "comorbidity", "nominal",
                ("BPHIGH6", "BPMEDS1"), ("BPHIGH6", "BPMEDS1"),
                "0 = no hypertension, 1 = hypertension untreated, 2 = hypertension treated."),
    DerivedSpec("chol_status", "feature", "CLINICAL", "comorbidity", "nominal",
                ("TOLDHI3", "CHOLMED3"), ("TOLDHI3", "CHOLMED3"),
                "0 = no high cholesterol, 1 = told high, untreated, 2 = on cholesterol medication."),
    DerivedSpec("is_rural", "feature", "SOCIAL", "ses", "binary", ("_URBSTAT",), ("_URBSTAT",),
                "1 = rural county (_URBSTAT 2), 0 = urban."),
    # ---- new row-wise features (raw sources stay) --------------------------
    DerivedSpec("n_comorbidities", "feature", "CLINICAL", "comorbidity", "numeric",
                N_COMORBIDITY_SOURCES, (),
                "Number of reported conditions among stroke, diabetes, asthma, COPD, kidney "
                "disease, arthritis, depression, skin cancer, other cancer (all present in both years)."),
    DerivedSpec("poor_health_days", "feature", "CLINICAL", "health_status", "numeric",
                ("PHYSHLTH", "MENTHLTH"), (),
                "min(PHYSHLTH + MENTHLTH, 30): days of poor physical or mental health."),
    DerivedSpec("any_functional_limitation", "feature", "CLINICAL", "functional", "binary",
                FUNCTIONAL_SOURCES, (),
                "1 if any of walking/dressing/errands/cognition/hearing/vision difficulty is reported."),
    # ---- audit column ------------------------------------------------------
    DerivedSpec("sdoh_module", "audit", None, "audit", "binary", SDOH_SOURCES, (),
                "1 if the respondent answered at least one SDOH item (module asked in their "
                "state), else 0. Audit only, never a feature (Phase 3 sensitivity analysis)."),
]
DERIVED_BY_NAME: dict[str, DerivedSpec] = {d.name: d for d in DERIVED}

# Missingness that is structural (skip pattern / optional module), not item non-response.
# Everything not listed here (and not in the SDOH group) is item non-response.
STRUCTURAL_MISSING: dict[str, str] = {
    "chol_status": "cholesterol never checked (TOLDHI3 not asked) + item non-response",
}


def missing_kind(name: str) -> str:
    """Label the dominant source of NaNs for a cleaned feature (structural vs item non-response)."""
    if name in STRUCTURAL_MISSING:
        return "mixed: " + STRUCTURAL_MISSING[name]
    spec = CATALOGUE_BY_NAME.get(name)
    if spec is not None and spec.group == "sdoh":
        return "structural: SDOH module not asked in respondent's state (+ item non-response)"
    if name == "_BMI5":
        return "item non-response (+ BMI outlier rule)"
    return "item non-response"


# --------------------------------------------------------------------------- #
# Integrity checks (fail loudly at import)
# --------------------------------------------------------------------------- #
def _check_catalogue() -> None:
    """Validate catalogue consistency; raise ValueError on any problem."""
    names = [v.name for v in CATALOGUE]
    if len(names) != len(set(names)):
        dup = sorted({n for n in names if names.count(n) > 1})
        raise ValueError(f"Duplicate catalogue names: {dup}")
    for v in CATALOGUE:
        if v.role not in ROLES:
            raise ValueError(f"{v.name}: unknown role {v.role!r}")
        if v.tier is not None and v.tier not in TIERS:
            raise ValueError(f"{v.name}: unknown tier {v.tier!r}")
        if (v.role == "feature") != (v.tier is not None):
            raise ValueError(f"{v.name}: tier must be set iff role == 'feature'")
        if v.vtype not in VTYPES:
            raise ValueError(f"{v.name}: unknown vtype {v.vtype!r}")
        if v.family not in FAMILIES:
            raise ValueError(f"{v.name}: unknown family {v.family!r}")
        fam = FAMILIES[v.family]
        if v.family not in ("RAW",) and fam["valid"] is None and v.valid_override is None:
            raise ValueError(f"{v.name}: family {v.family} requires valid_override")
    for role, expected in (("target", 1), ("weight", 1)):
        n = sum(v.role == role for v in CATALOGUE)
        if n != expected:
            raise ValueError(f"Expected exactly {expected} {role} variable, found {n}")
    if CATALOGUE_BY_NAME[TARGET].role != "target" or CATALOGUE_BY_NAME[WEIGHT].role != "weight":
        raise ValueError("TARGET/WEIGHT constants do not match the catalogue roles")
    for year, missing in CODEBOOK_MISSING.items():
        unknown = [m for m in missing if m not in CATALOGUE_BY_NAME]
        if unknown:
            raise ValueError(f"CODEBOOK_MISSING[{year}] lists non-catalogue names: {unknown}")
    for (name, _year), codes in KNOWN_ANOMALIES.items():
        if name not in CATALOGUE_BY_NAME:
            raise ValueError(f"KNOWN_ANOMALIES refers to non-catalogue name {name!r}")
        if not codes:
            raise ValueError(f"KNOWN_ANOMALIES[{name!r}] is empty")
    for year, ren in YEAR_RENAMES.items():
        unknown = [new for new in ren.values() if new not in CATALOGUE_BY_NAME]
        if unknown:
            raise ValueError(f"YEAR_RENAMES[{year}] targets non-catalogue names: {unknown}")
    derived_names = [d.name for d in DERIVED]
    if len(derived_names) != len(set(derived_names)) or set(derived_names) & set(names):
        raise ValueError("Derived column names must be unique and not collide with the catalogue")
    for d in DERIVED:
        if d.role not in ("feature", "audit"):
            raise ValueError(f"{d.name}: derived role must be 'feature' or 'audit'")
        if (d.role == "feature") != (d.tier is not None) or (d.tier and d.tier not in TIERS):
            raise ValueError(f"{d.name}: tier must be set (and valid) iff role == 'feature'")
        if d.vtype not in VTYPES:
            raise ValueError(f"{d.name}: unknown vtype {d.vtype!r}")
        bad = [s for s in d.sources + d.replaces if s not in CATALOGUE_BY_NAME]
        if bad or not d.sources or not set(d.replaces) <= set(d.sources):
            raise ValueError(f"{d.name}: invalid sources/replaces {bad}")
        if d.tier is not None and any(CATALOGUE_BY_NAME[s].tier != d.tier for s in d.sources):
            raise ValueError(f"{d.name}: all sources must belong to tier {d.tier}")
    absent_somewhere = {n for miss in CODEBOOK_MISSING.values() for n in miss}
    clash = absent_somewhere & set(N_COMORBIDITY_SOURCES)
    if clash:
        raise ValueError(f"n_comorbidities sources must exist in both years; absent: {sorted(clash)}")


_check_catalogue()


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def codes_for(spec: VarSpec) -> dict[str, Any]:
    """Return the effective coding rules for a variable (family + override).

    Keys: ``valid`` (frozenset, (lo, hi) tuple or None = unchecked),
    ``zero_codes``, ``missing_codes``, ``transform``.
    """
    rules = dict(FAMILIES[spec.family])
    if spec.valid_override is not None:
        rules["valid"] = spec.valid_override
    return rules


def get_vars(
    role: str | None = None, tier: str | None = None, group: str | None = None
) -> list[str]:
    """Names of catalogue variables matching all given filters (catalogue order)."""
    return [
        v.name
        for v in CATALOGUE
        if (role is None or v.role == role)
        and (tier is None or v.tier == tier)
        and (group is None or v.group == group)
    ]


def tier_features(tier: str, available: set[str] | None = None) -> list[str]:
    """Feature names of an experiment tier.

    DEMO -> DEMO; CLINICAL -> DEMO + CLINICAL; SOCIAL -> DEMO + SOCIAL;
    COMBINED -> union of all three. ``available`` restricts the result to
    columns that exist (e.g. the COMMON tier is built by passing the
    intersection of both years' usable columns).
    """
    tier = tier.upper()
    parts: dict[str, tuple[str, ...]] = {
        "DEMO": ("DEMO",),
        "CLINICAL": ("DEMO", "CLINICAL"),
        "SOCIAL": ("DEMO", "SOCIAL"),
        "COMBINED": ("DEMO", "CLINICAL", "SOCIAL"),
    }
    if tier not in parts:
        raise ValueError(
            f"Unknown tier {tier!r}; expected one of {sorted(parts)} "
            "(COMMON is derived from the availability matrix via `available`)."
        )
    names = [v.name for v in CATALOGUE if v.role == "feature" and v.tier in parts[tier]]
    if available is not None:
        names = [n for n in names if n in available]
    return names


def model_features(tier: str, available_raw: set[str] | None = None) -> list[str]:
    """Model-ready feature names of a tier, i.e. the columns of the cleaned frame.

    Starts from the raw tier (:func:`tier_features`), removes raw columns that a
    recode supersedes (``DerivedSpec.replaces``) and adds every derived feature whose
    sources all belong to the tier. ``available_raw`` restricts raw columns to those
    that exist, and derived features to those whose sources all exist; passing the
    COMMON raw names yields the COMMON tier (a derived feature is COMMON iff all of
    its inputs are).
    """
    base = tier_features(tier)
    in_tier = set(base)
    replaced = {r for d in DERIVED if d.role == "feature" for r in d.replaces}
    names = [n for n in base if n not in replaced and (available_raw is None or n in available_raw)]
    for d in DERIVED:
        if d.role != "feature" or not set(d.sources) <= in_tier:
            continue
        if available_raw is None or set(d.sources) <= available_raw:
            names.append(d.name)
    return _unique(names)


def _unique(seq: list[str]) -> list[str]:
    """De-duplicate while keeping order."""
    return list(dict.fromkeys(seq))


# Every column read from the XPT files: target + features + forbidden +
# leakage_demo + weight + audit.
ALL_LOAD_COLUMNS: list[str] = _unique(
    get_vars(role="target")
    + get_vars(role="feature")
    + get_vars(role="forbidden")
    + get_vars(role="leakage_demo")
    + get_vars(role="weight")
    + get_vars(role="audit")
)

# Readable names for model features, taken from the 2023 CDC codebook SAS labels
# (docs/codebook/USCODE23_LLCP_021924.HTML) and, for derived columns, from the
# source labels plus the cleaned coding in DERIVED. Used by thesis figures.
# Recoded binaries keep the cleaned direction (1 = the named state).
FEATURE_LABELS: dict[str, str] = {
    "_AGEG5YR": "Age in five-year categories",
    "GENHLTH": "General health",
    "PHYSHLTH": "Days physical health not good",
    "MENTHLTH": "Days mental health not good",
    "CVDSTRK3": "Ever diagnosed with a stroke",
    "ASTHMA3": "Ever told had asthma",
    "CHCCOPD3": "Ever told COPD, emphysema or chronic bronchitis",
    "CHCKDNY2": "Ever told kidney disease",
    "HAVARTH4": "Told had arthritis",
    "ADDEPEV3": "Ever told a depressive disorder",
    "CHCSCNC1": "Ever told skin cancer (not melanoma)",
    "CHCOCNC1": "Ever told melanoma or other cancer",
    "_BMI5": "Body mass index",
    "DIFFWALK": "Difficulty walking or climbing stairs",
    "DIFFDRES": "Difficulty dressing or bathing",
    "DIFFALON": "Difficulty doing errands alone",
    "DECIDE": "Difficulty concentrating or remembering",
    "DEAF": "Deaf or serious difficulty hearing",
    "BLIND": "Blind or difficulty seeing",
    "_SMOKER3": "Smoking status (1 = every day, 2 = some days, 3 = former, 4 = never)",
    "ECIGNOW2": "E-cigarette use",
    "_RFBING6": "Binge drinker (calculated)",
    "DRNKANY6": "Any alcoholic drink in past 30 days",
    "_TOTINDA": "No leisure-time physical activity (calculated)",
    "EDUCA": "Education level",
    "INCOME3": "Income level",
    "EMPLOY1": "Employment status",
    "MARITAL": "Marital status",
    "RENTHOM1": "Own or rent home",
    "VETERAN3": "Veteran",
    "CHILDREN": "Number of children in household",
    "_HLTHPL1": "Uninsured (calculated)",
    "PERSDOC3": "Personal health care provider",
    "MEDCOST1": "Could not afford to see doctor",
    "CHECKUP1": "Time since last routine checkup",
    "SDLONELY": "How often feel lonely",
    "SDHEMPLY": "Lost employment or hours reduced",
    "FOODSTMP": "Received food stamps (SNAP)",
    "SDHFOOD1": "Food did not last, no money for more",
    "SDHBILLS": "Could not pay mortgage, rent or utility bills",
    "SDHUTILS": "Utility shut-off threatened",
    "SDHTRNSP": "Lack of reliable transportation",
    "SDHSTRE1": "How often felt stress",
    "LSATISFY": "Satisfaction with life",
    "EMTSUPRT": "How often get emotional support needed",
    "is_female": "Female (calculated sex)",
    "diabetes_status": "Diabetes status",
    "bp_status": "Blood pressure status",
    "bp_treated": "Blood pressure treatment",
    "chol_status": "Cholesterol status",
    "is_rural": "Rural county (urban/rural status)",
    "n_comorbidities": "Number of comorbidities",
    "poor_health_days": "Days of poor physical or mental health",
    "any_functional_limitation": "Any functional limitation",
}


def feature_label(name: str) -> str:
    """Readable thesis label for a cleaned model feature."""
    if name not in FEATURE_LABELS:
        raise KeyError(f"No FEATURE_LABELS entry for {name!r}")
    return FEATURE_LABELS[name]


def _check_feature_labels() -> None:
    """Every COMBINED model feature must have exactly one readable label."""
    expected = set(model_features("COMBINED"))
    got = set(FEATURE_LABELS)
    missing = sorted(expected - got)
    extra = sorted(got - expected)
    if missing or extra:
        raise ValueError(f"FEATURE_LABELS mismatch; missing={missing}, extra={extra}")
    if any(not label.strip() for label in FEATURE_LABELS.values()):
        raise ValueError("FEATURE_LABELS contains an empty label")
    smoker = FEATURE_LABELS["_SMOKER3"]
    if "1 = every day" not in smoker or "4 = never" not in smoker:
        raise ValueError("_SMOKER3 label must state the coding 1 = every day ... 4 = never")


_check_feature_labels()
