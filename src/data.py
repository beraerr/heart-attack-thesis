"""Loading of BRFSS SAS-transport (XPT) files with a parquet cache.

Only raw codes are returned here. Decoding of special codes (7/9/88/...) is
done later, exclusively through the catalogue in :mod:`src.config`.
"""
from __future__ import annotations

import logging
import time
from pathlib import Path

import pandas as pd
import pyreadstat

from src import config

logger = logging.getLogger(__name__)
if not logger.handlers:  # make the load log visible in notebooks without extra setup
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("%(asctime)s %(name)s: %(message)s", "%H:%M:%S"))
    logger.addHandler(_handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False

# The CDC XPT headers contain non-UTF-8 bytes in variable labels.
XPT_ENCODING = "latin1"


def xpt_path(year: int) -> Path:
    """Path of the raw XPT file for ``year``; raise if it is not there."""
    path = config.DATA_RAW / f"LLCP{year}.XPT"
    if not path.exists():
        raise FileNotFoundError(
            f"BRFSS file for {year} not found at {path}. Download LLCP{year}.XPT "
            f"from the CDC BRFSS site and place it in {config.DATA_RAW}."
        )
    return path


def list_xpt_columns(year: int) -> list[str]:
    """Column names of the raw XPT file (read from the header only)."""
    _, meta = pyreadstat.read_xport(
        str(xpt_path(year)), metadataonly=True, encoding=XPT_ENCODING
    )
    return list(meta.column_names)


def parquet_path(year: int) -> Path:
    """Location of the cached selection of raw columns for ``year``."""
    return config.DATA_INTERIM / f"brfss{year}_selected.parquet"


def load_raw(year: int, force: bool = False) -> tuple[pd.DataFrame, list[str]]:
    """Load the catalogue columns of one BRFSS year with raw (undecoded) codes.

    Steps: read only the needed XPT columns, apply ``YEAR_RENAMES`` so both
    years use the 2023 names, downcast to float32, add ``YEAR`` and cache to
    ``data/interim/brfss{year}_selected.parquet``.

    Returns:
        (df, missing) where ``missing`` lists catalogue columns (2023 names)
        that the year's XPT file does not contain.
    """
    cache = parquet_path(year)
    if cache.exists() and not force:
        df = pd.read_parquet(cache)
        missing = [c for c in config.ALL_LOAD_COLUMNS if c not in df.columns]
        logger.info("%d: loaded cache %s shape=%s", year, cache.name, df.shape)
        return df, missing

    start = time.perf_counter()
    renames = config.YEAR_RENAMES.get(year, {})  # {name in this year's file: 2023 name}
    to_file_name = {new: old for old, new in renames.items()}
    available = set(list_xpt_columns(year))
    wanted = {c: to_file_name.get(c, c) for c in config.ALL_LOAD_COLUMNS}  # 2023 name -> file name
    usecols = [file_name for file_name in wanted.values() if file_name in available]
    missing = [c for c, file_name in wanted.items() if file_name not in available]
    if not usecols:
        raise ValueError(f"None of the catalogue columns were found in LLCP{year}.XPT")

    df, _ = pyreadstat.read_xport(
        str(xpt_path(year)), usecols=usecols, encoding=XPT_ENCODING
    )
    df = df.rename(columns=renames)

    non_numeric = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]
    if non_numeric:
        raise TypeError(f"Unexpected non-numeric columns in LLCP{year}.XPT: {non_numeric}")
    df = df.astype("float32")
    df.insert(0, "YEAR", year)  # int64 scalar; stored as int16 below
    df["YEAR"] = df["YEAR"].astype("int16")

    df.to_parquet(cache, index=False)
    elapsed = time.perf_counter() - start
    logger.info(
        "%d: read XPT shape=%s, %.1f s, %.1f MB; %d catalogue columns missing: %s",
        year, df.shape, elapsed, df.memory_usage(deep=True).sum() / 1e6, len(missing), missing,
    )
    return df, missing
