"""Read a folder of CSV files, and say what each copy is."""

from __future__ import annotations

import itertools
import re
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .matching import Result


@dataclass
class Recording:
    """Consecutive rows of one file that belong to one person."""

    file: str
    values: np.ndarray
    time: np.ndarray | None = None
    person: str | int | None = None
    first_row: int = 0  # rows of the file before this recording
    label: str = ""


def exact_csv(path: Path, **options) -> pd.DataFrame:
    """pandas.read_csv, exact to the last bit, because copies are judged on bits."""
    # before pandas 3.1 the default can be off in the last bit; from then on it is exact, and
    # the option gives a deprecation warning
    if tuple(map(int, pd.__version__.split(".")[:2])) < (3, 1):
        options["float_precision"] = "round_trip"
    return pd.read_csv(path, **options)


def _equal_rows_only(path: Path, sep: str, header: bool, dtype: dict | None) -> pd.DataFrame:
    """All columns of a file, or a ValueError if a row has more fields than the first line.

    When the rows are longer than the header, pandas takes the first column for row names and
    moves the others along without a warning. Read as two plain rows, the header and the
    first row have to match, so that is tried first. Longer rows further down only raise as
    long as pandas is not told which columns to use, so it reads all of them.
    """
    # one odd byte in a note should not stop the search
    options = {"sep": sep, "skipinitialspace": True, "encoding_errors": "backslashreplace"}
    if header:
        pd.read_csv(path, header=None, nrows=2, dtype=str, **options)
    with warnings.catch_warnings():
        # a column of numbers and text: fine if it is not used, and an error later if it is
        warnings.simplefilter("ignore", pd.errors.DtypeWarning)
        return exact_csv(path, header=0 if header else None, dtype=dtype, **options)


def cut(column: np.ndarray) -> list[tuple[int, int]]:
    """(start, end) of every run of equal values in a column."""
    edge = [0, *(np.flatnonzero(column[1:] != column[:-1]) + 1).tolist(), len(column)]
    return [(a, b) for a, b in itertools.pairwise(edge) if b > a]


def read_folder(
    folder: Path,
    columns: Sequence[str | int],
    *,
    time: str | int | None = None,
    person: str | int | None = None,
    person_from_name: str | None = None,
    pattern: str = "*.csv",
    sep: str = ",",
    header: bool = True,
) -> list[Recording]:
    """The recordings of every file under ``folder`` that matches ``pattern``.

    ``columns``, ``time`` and ``person`` are column names, or positions counted from 0
    when the files have no header. ``person_from_name`` is a regular expression that is
    looked up in the file's path below ``folder``; its first group names the person. Blank
    lines are skipped and not counted as rows. A file that does not fit, with rows longer than
    its header for example, raises a ValueError.
    """
    folder = Path(folder)
    columns = list(columns)
    wanted = list(dict.fromkeys([*columns, *(c for c in (time, person) if c is not None)]))
    out = []
    for path in sorted(p for p in folder.rglob(pattern) if p.is_file()):
        name = path.relative_to(folder).as_posix()
        who = None
        if person_from_name is not None:
            m = re.search(person_from_name, name)
            if m is None:
                raise ValueError(f"{name}: no person in the name ({person_from_name!r})")
            who = m[1] if m.re.groups else m[0]
        try:
            df = _equal_rows_only(path, sep, header, None if person is None else {person: str})
            if missing := [c for c in wanted if c not in df.columns]:
                there = f"no column {', '.join(map(str, missing))}"
                raise ValueError(there if header else f"only {len(df.columns)} columns")
            values = df[columns].to_numpy(np.float64)
            if person is not None and (df[person].isna() | (df[person].str.strip() == "")).any():
                raise ValueError(f"rows without a person in column {person}")
        except ValueError as e:  # also from pandas: text among the numbers, an empty file
            raise ValueError(f"{name}: {str(e).strip()}") from e
        owner = np.full(len(df), who, dtype=object)
        if person is not None:
            owner = df[person].to_numpy(object)
        stamps = None if time is None else df[time].to_numpy()
        for a, b in cut(owner):
            t = None if stamps is None else stamps[a:b]
            out.append(Recording(name, values[a:b], t, owner[a], a))
    return out


def table_rows(recs: Sequence[Recording], result: Result, min_rows: int) -> list[dict]:
    """One table row per copy; rows are counted from 1 and both ends are included."""
    out = []
    for ra, a, rb, b, n in result.copies.tolist():
        A, B = recs[ra], recs[rb]
        if A.person != B.person:
            relation = "different people"
        elif A.file == B.file:
            relation = "same file"
        else:
            relation = "different files" if A.person is None else "same person"
        x = A.values[a : a + n]
        distinct = 1 + int((x[1:] != x[:-1]).any(axis=1).sum())
        spread = float(np.sqrt((x**2).sum(axis=1)).std())
        row = {"rows": n, "relation": relation}
        for side, r, at in (("a", A, A.first_row + a + 1), ("b", B, B.first_row + b + 1)):
            row |= {
                f"file_{side}": r.file,
                f"person_{side}": r.person,
                f"label_{side}": r.label,
                f"first_{side}": at,
                f"last_{side}": at + n - 1,
            }
        if A.time is not None and B.time is not None:
            row["same_time"] = bool(np.array_equal(A.time[a : a + n], B.time[b : b + n]))
        # one block of the copy moved, or it would not be here, but the rest may be stuck
        row["still"] = distinct < min_rows / 2 or spread < 3 * result.profiles[ra].step
        out.append(row)
    return out
