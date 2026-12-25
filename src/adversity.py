"""Phase 6 helpers: childhood adversity, unfair treatment and caregiving, added to Phase 5.

These optional modules were asked in different states, so each one gets its own group of
respondents. The rules of Phase 5 stay the same: complete answers to every feature used, and all
models of a comparison see the same people. ``src.psychosocial`` is imported and not changed.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pyreadstat

from src import config, data, psychosocial as ps

YES_NO = {1: 1.0, 2: 0.0}
OFTEN = {1: 0.0, 2: 1.0, 3: 1.0}                                 # never / once / more than once -> any
TREATED = {1: 1.0, 4: 1.0, 2: 0.0, 3: 0.0, 5: 0.0}               # worse than all or some other groups -> 1
CHILDHOOD_TIME = {1: 1.0, 2: 2.0, 3: 3.0, 4: 4.0, 5: 5.0}
MISSING_CODES = {7, 9}

# raw column -> decoding map (codes 7 and 9 and blank become NaN; any other code raises)
ACE_RAW: dict[str, dict] = {
    "ACEDEPRS": YES_NO, "ACEDRINK": YES_NO, "ACEDRUGS": YES_NO, "ACEPRISN": YES_NO,
    "ACEDIVRC": {1: 1.0, 2: 0.0, 8: 0.0},                        # 8 = parents not married
    "ACEPUNCH": OFTEN, "ACEHURT1": OFTEN, "ACESWEAR": OFTEN,
    "ACETOUCH": OFTEN, "ACETTHEM": OFTEN, "ACEHVSEX": OFTEN,
    "ACEADSAF": CHILDHOOD_TIME, "ACEADNED": CHILDHOOD_TIME,
}
UNFAIR_RAW: dict[str, dict] = {"RRTREAT": TREATED, "RRHCARE4": TREATED, "RRPHYSM2": YES_NO}
CARE_RAW: dict[str, dict] = {"CAREGIV1": {1: 1.0, 2: 0.0, 8: 1.0}}  # 8 = the person cared for died in the last 30 days
RAW = {"ace": ACE_RAW, "unfair": UNFAIR_RAW, "care": CARE_RAW}

# The usual eight ACE categories; the score counts how many are present.
ACE_CATEGORIES: dict[str, tuple[str, ...]] = {
    "ace_mental_illness": ("ACEDEPRS",), "ace_substance_use": ("ACEDRINK", "ACEDRUGS"), "ace_prison": ("ACEPRISN",),
    "ace_divorce": ("ACEDIVRC",), "ace_violence_at_home": ("ACEPUNCH",), "ace_physical": ("ACEHURT1",),
    "ace_emotional": ("ACESWEAR",), "ace_sexual": ("ACETOUCH", "ACETTHEM", "ACEHVSEX"),
}
GROUPS: dict[str, list[str]] = {
    "ace": [*ACE_CATEGORIES, "ace_score", "ACEADSAF", "ACEADNED"],
    "unfair": list(UNFAIR_RAW),
    "care": list(CARE_RAW),
}


def load_extra(year: int, groups: tuple[str, ...]) -> pd.DataFrame:
    """Decoded extra features of ``groups``; the index is the row number of the XPT file."""
    maps = {c: m for g in groups for c, m in RAW[g].items()}
    missing = set(maps) - set(data.list_xpt_columns(year))
    if missing:
        raise KeyError(f"LLCP{year}.XPT lacks {sorted(missing)}")
    raw, _ = pyreadstat.read_xport(str(data.xpt_path(year)), usecols=list(maps), encoding=data.XPT_ENCODING)
    out = pd.DataFrame(index=raw.index)
    for c, m in maps.items():
        unknown = set(raw[c].dropna().unique()) - set(m) - MISSING_CODES
        if unknown:
            raise ValueError(f"{c} {year}: unexpected codes {sorted(unknown)}")
        out[c] = raw[c].map(m).astype("float32")
    if "ace" in groups:
        for name, parts in ACE_CATEGORIES.items():
            out[name] = out[list(parts)].max(axis=1, skipna=False)
        out["ace_score"] = out[list(ACE_CATEGORIES)].sum(axis=1, skipna=False)
    return out[[f for g in groups for f in GROUPS[g]]]


def group_sizes(df: pd.DataFrame) -> pd.DataFrame:
    """Respondents with complete answers for every combination of question groups that is considered."""
    clinical = ps.BLOCKS["base"] + ps.BLOCKS["clinical"]
    psychosocial = [f for b in ps.PSYCHOSOCIAL_BLOCKS for f in ps.BLOCKS[b]]
    combos = {
        "clinical + childhood": clinical + GROUPS["ace"],
        "clinical + unfair treatment": clinical + GROUPS["unfair"],
        "clinical + caregiving": clinical + GROUPS["care"],
        "clinical + psychosocial": clinical + psychosocial,
        "clinical + psychosocial + childhood": clinical + psychosocial + GROUPS["ace"],
        "clinical + psychosocial + unfair treatment": clinical + psychosocial + GROUPS["unfair"],
        "clinical + psychosocial + caregiving": clinical + psychosocial + GROUPS["care"],
        "clinical + psychosocial + childhood + unfair treatment": clinical + psychosocial + GROUPS["ace"] + GROUPS["unfair"],
        "everything together": clinical + psychosocial + [f for g in GROUPS.values() for f in g],
    }
    rows = []
    for name, cols in combos.items():
        k = ps.complete(df, cols)
        rows.append({"questions answered completely": name, "n": len(k), "mi": int(k[ps.Y].sum()),
                     "mi_pct": 100 * k[ps.Y].mean() if len(k) else np.nan})
    return pd.DataFrame(rows)


def added_value_sets(group: str, psychosocial: bool, year: int = 2023) -> tuple[dict[str, list[str]], list[tuple[str, str]]]:
    """Models with and without ``group``, and the pairs to compare."""
    base, extra = ps.feature_sets(year), GROUPS[group]
    starts = ["base", "clinical"] + (["psychosocial", "combined"] if psychosocial else [])
    sets, pairs = {}, []
    for s in starts:
        sets[s], sets[f"{s}+{group}"] = base[s], base[s] + extra
        pairs.append((f"{s}+{group}", s))
    return sets, pairs
