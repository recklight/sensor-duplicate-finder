"""Search for bit-identical stretches inside and between recordings.

Every block of ``min_rows`` rows that can serve as a start is hashed. Blocks with equal
hashes are compared value by value and then grown in both directions to the first row that
differs. The copy can sit at any offset, and a still part in its middle does not cut it in
two, but a stretch that is still from end to end is never reported.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from .resolution import Profile, profile_all

_M1 = np.uint64(0x9E3779B97F4A7C15)
_M2 = np.uint64(0xC2B2AE3D27D4EB4F)


@dataclass
class Result:
    # one row per copy: recording a, first row in a, recording b, first row in b, rows
    copies: np.ndarray
    profiles: list[Profile]
    starts: int  # places where a block of min_rows rows can begin
    unusable: int  # how many of them are too still, or have a lost row, to serve as a start


def plain_floats(x: np.ndarray) -> np.ndarray:
    """A float64 copy in which equal values have equal bits: one kind of zero, one of NaN."""
    a = np.array(x, dtype=np.float64, order="C")
    a[a == 0] = 0.0
    a[np.isnan(a)] = np.nan
    return a if a.ndim == 2 else a[:, None]


def _bits(a: np.ndarray) -> np.ndarray:
    return a.view(np.uint64)


def _fingerprints(a: np.ndarray, n: int) -> np.ndarray:
    """One hash per block of ``n`` consecutive rows; the products wrap on purpose."""
    row = np.zeros(a.shape[0], dtype=np.uint64)
    out = np.zeros(a.shape[0] - n + 1, dtype=np.uint64)
    with np.errstate(over="ignore"):
        for column in _bits(a).T:
            row = row * _M1 + (column ^ _M2)
        for j in range(n):
            out = out * _M1 + (row[j : j + out.size] ^ _M2)
    return out


def _third_value_at(col: np.ndarray) -> np.ndarray:
    """For each row, the first row from there on where a third distinct value has appeared.

    ``len(col)`` when there is none. Between two values the runs of equal readings
    alternate, so the third one shows up at the first run that differs from the run two back.
    """
    n = col.size
    start = np.concatenate(([0], np.flatnonzero(col[1:] != col[:-1]) + 1))
    m = start.size
    value = col[start]
    third = np.zeros(m, dtype=bool)
    third[2:] = value[2:] != value[:-2]
    first = np.minimum.accumulate(np.where(third, np.arange(m), m)[::-1])[::-1]
    run = np.full(m, m)
    run[: max(m - 2, 0)] = first[2:]
    at = np.where(run < m, start[np.minimum(run, m - 1)], n)
    return np.repeat(at, np.diff(np.append(start, n)))


def _window_totals(x: np.ndarray, n: int) -> np.ndarray:
    """The sum of every ``n`` neighbouring values."""
    total = np.cumsum(np.concatenate(([0.0], x)), dtype=np.float64)
    return total[n:] - total[:-n]


def usable_starts(a: np.ndarray, min_rows: int, profile: Profile) -> np.ndarray:
    """Whether the block beginning at each row can serve as a start.

    Two still or saturated stretches agree without being copies, so a start needs at least
    three distinct values in every channel, a magnitude whose standard deviation is at
    least three steps, no lost row, and no channel that spends more than half the block at
    the recording's own minimum or maximum.
    """
    n = a.shape[0] - min_rows + 1
    if n <= 0:
        return np.zeros(0, dtype=bool)
    magnitude = np.sqrt(np.sum(a**2, axis=1))
    good = ~np.isnan(magnitude)
    ok = _window_totals(good.astype(np.float64), min_rows) == min_rows
    # centred first, so the running sums stay small and the variance does not cancel badly
    centred = np.where(good, magnitude - (magnitude[good].mean() if good.any() else 0.0), 0.0)
    mean = _window_totals(centred, min_rows) / min_rows
    var = np.maximum(_window_totals(centred**2, min_rows) / min_rows - mean**2, 0.0)
    ok &= np.sqrt(var) >= 3.0 * profile.step
    for j, column in enumerate(_bits(a).T):
        ok &= _third_value_at(column)[:n] < np.arange(n) + min_rows
        at_edge = (a[:, j] == profile.lo[j]) | (a[:, j] == profile.hi[j])
        ok &= _window_totals(at_edge.astype(np.float64), min_rows) * 2 <= min_rows
    return ok


def _pairs(keys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Every pair of positions with equal keys in a sorted array."""
    first = np.concatenate(([0], np.flatnonzero(keys[1:] != keys[:-1]) + 1))
    size = np.diff(np.append(first, keys.size))
    left, right = [np.zeros(0, np.int64)], [np.zeros(0, np.int64)]
    for s in np.unique(size[size >= 2]):
        at = first[size == s][:, None]
        i, j = np.triu_indices(int(s), k=1)
        left.append((at + i).ravel())
        right.append((at + j).ravel())
    return np.concatenate(left), np.concatenate(right)


def _matching_blocks(data: list[np.ndarray], usable: list[np.ndarray], n: int) -> np.ndarray:
    """Pairs of starts whose blocks agree bit for bit: rows of (rec a, row a, rec b, row b)."""
    keys, rec, row = [], [], []
    for r, (a, mask) in enumerate(zip(data, usable, strict=True)):
        at = np.flatnonzero(mask)
        if at.size:
            keys.append(_fingerprints(a, n)[at])
            rec.append(np.full(at.size, r, dtype=np.int64))
            row.append(at)
    if not keys:
        return np.zeros((0, 4), dtype=np.int64)
    # built in the order (recording, row), and a stable sort keeps it inside equal keys,
    # so side a is always the earlier one
    k, rec, row = map(np.concatenate, (keys, rec, row))
    order = np.argsort(k, kind="stable")
    k, rec, row = k[order], rec[order], row[order]
    i, j = _pairs(k)
    # inside one recording a block that overlaps itself is a repeating movement, not a copy
    keep = (rec[i] != rec[j]) | (row[j] - row[i] >= n)
    i, j = i[keep], j[keep]
    P = np.stack([rec[i], row[i], rec[j], row[j]], axis=1)
    # equal hashes can still be different values; in pieces, to keep the memory flat
    same = np.zeros(P.shape[0], dtype=bool)
    span = np.arange(n)
    for at in range(0, P.shape[0], 4096):
        part = P[at : at + 4096]
        for a, b in {(int(a), int(b)) for a, b in part[:, [0, 2]]}:
            here = np.flatnonzero((part[:, 0] == a) & (part[:, 2] == b))
            left = data[a][part[here, 1][:, None] + span]
            right = data[b][part[here, 3][:, None] + span]
            same[at + here] = (_bits(left) == _bits(right)).all(axis=(1, 2))
    return P[same]


def _agree_for(a: np.ndarray, b: np.ndarray) -> int:
    """How many rows of ``a`` and ``b`` agree from the top on."""
    done, step = 0, 64
    top = min(len(a), len(b))
    while done < top:
        end = min(done + step, top)
        differ = np.flatnonzero((_bits(a[done:end]) != _bits(b[done:end])).any(axis=1))
        if differ.size:
            return done + int(differ[0])
        done, step = end, step * 4
    return top


def _outermost(copies: np.ndarray) -> np.ndarray:
    """Leave out a copy when another one between the same two recordings holds both its sides."""
    inner = np.zeros(len(copies), dtype=bool)
    for pair in np.unique(copies[:, [0, 2]], axis=0):
        at = np.flatnonzero((copies[:, [0, 2]] == pair).all(axis=1))
        first = copies[at][:, [1, 3]]
        last = first + copies[at, 4:]
        held = ((first[:, None] >= first) & (last[:, None] <= last)).all(axis=2)
        np.fill_diagonal(held, False)
        inner[at] = held.any(axis=1)
    return copies[~inner]


def find_duplicates(recordings: Sequence[np.ndarray], min_rows: int) -> Result:
    """Every stretch of at least ``min_rows`` rows that occurs twice, bit for bit.

    ``recordings`` are arrays of shape (rows, channels) from one kind of sensor. Each
    occurrence is paired with each other one, so three copies of a stretch give three
    rows. Within one recording the two sides start at least ``min_rows`` apart.
    """
    n = int(min_rows)
    data = [plain_floats(r) for r in recordings]
    profiles = profile_all(data)
    usable = [usable_starts(a, n, profile) for a, profile in zip(data, profiles, strict=True)]
    P = _matching_blocks(data, usable, n)
    # along each diagonal (both recordings and the distance between the two sides fixed),
    # one copy is grown from its first block and the blocks inside it are skipped
    shift = P[:, 3] - P[:, 1]
    P = P[np.lexsort((P[:, 1], shift, P[:, 2], P[:, 0]))]
    found = set()
    diagonal, end = None, -1
    for ra, a, rb, b in P.tolist():
        if (ra, rb, b - a) == diagonal and a < end:
            continue
        A, B = data[ra], data[rb]
        before = _agree_for(A[:a][::-1], B[:b][::-1])
        after = _agree_for(A[a + n :], B[b + n :])
        found.add((ra, a - before, rb, b - before, before + n + after))
        diagonal, end = (ra, rb, b - a), a + n + after
    copies = np.array(sorted(found), dtype=np.int64).reshape(-1, 5)
    starts = sum(u.size for u in usable)
    unusable = starts - sum(int(u.sum()) for u in usable)
    return Result(_outermost(copies), profiles, starts, unusable)
