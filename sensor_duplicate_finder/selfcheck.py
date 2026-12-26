"""Check the search on the data at hand: copy a few pieces in memory and look for them.

A result of zero only means something if the search would have found a copy in these very
recordings. So pieces of the recordings are written over other places, within a recording
and between two people, and each one has to come back with the exact rows.
"""

from __future__ import annotations

from collections.abc import Hashable, Sequence
from dataclasses import dataclass

import numpy as np

from .matching import find_duplicates, plain_floats, usable_starts
from .resolution import profile_all

TRIES = 2000


@dataclass
class Planted:
    kind: str  # "within" a recording or "between" two owners
    a: int  # recording and first row the piece is taken from
    a_row: int
    b: int  # recording and first row it is written to
    b_row: int
    rows: int
    found: bool = False


def _pick(kind, data, profiles, owners, free, n, rng) -> Planted | None:
    """One piece of n to 4n rows and a place for it, or None if nothing fits."""
    free = sorted(free)
    for _ in range(TRIES if free else 0):
        rows = max(n, int(np.exp(rng.uniform(np.log(n), np.log(4 * n)))))
        a = int(rng.choice(free))
        room = len(data[a]) - rows
        if room < 0:
            continue
        a_row = int(rng.integers(0, room + 1))
        if not usable_starts(data[a][a_row : a_row + rows], n, profiles[a]).any():
            continue
        if kind == "within":
            b, at = a, np.arange(room + 1)
            # n untouched rows between the two sides keep them from running into each other
            at = at[np.abs(at - a_row) >= rows + n]
        else:
            others = [r for r in free if owners[r] != owners[a] and len(data[r]) >= rows]
            if not others:
                continue
            b = int(rng.choice(others))
            at = np.arange(len(data[b]) - rows + 1)
        if at.size:
            return Planted(kind, a, a_row, b, int(rng.choice(at)), rows)
    return None


def _answer(p: Planted, A: np.ndarray, B: np.ndarray) -> tuple[int, int, int, int, int]:
    """The copy the search should report, by comparing all rows one after the other.

    It can be longer than the piece: the rows around both places may happen to agree.
    """
    shift = p.b_row - p.a_row
    lo, hi = max(0, -shift), min(len(A), len(B) - shift)
    same = (A[lo:hi].view(np.uint64) == B[lo + shift : hi + shift].view(np.uint64)).all(axis=1)
    different = np.flatnonzero(~same) + lo
    start = int((different[different < p.a_row] + 1).max(initial=lo))
    end = int(different[different >= p.a_row].min(initial=hi))
    sides = sorted([(p.a, start), (p.b, start + shift)])
    return (*sides[0], *sides[1], end - start)


def rehearse(
    recordings: Sequence[np.ndarray],
    owners: Sequence[Hashable],
    min_rows: int,
    *,
    each: int = 5,
    seed: int = 0,
) -> list[Planted]:
    """Plant ``each`` pieces of both kinds and mark the ones the search returns exactly.

    ``owners`` names the person (or the file) behind each recording. A recording takes
    part in one planting at a time, so few recordings mean several rounds. The list is
    shorter than ``2 * each`` when the recordings leave no place for a kind.
    """
    rng = np.random.default_rng(seed)
    data = [plain_floats(r) for r in recordings]
    profiles = profile_all(data)
    out: list[Planted] = []
    todo = ["within"] * each + ["between"] * each
    while todo:
        free, planted, left = set(range(len(data))), [], []
        for kind in todo:
            p = _pick(kind, data, profiles, owners, free, min_rows, rng)
            if p is None:
                left.append(kind)
            else:
                planted.append(p)
                free -= {p.a, p.b}
        if not planted:
            break
        version = list(data)
        for p in planted:
            version[p.b] = data[p.b].copy()
            version[p.b][p.b_row : p.b_row + p.rows] = data[p.a][p.a_row : p.a_row + p.rows]
        copies = set(map(tuple, find_duplicates(version, min_rows).copies.tolist()))
        for p in planted:
            p.found = _answer(p, version[p.a], version[p.b]) in copies
        out += planted
        todo = left
    return out
