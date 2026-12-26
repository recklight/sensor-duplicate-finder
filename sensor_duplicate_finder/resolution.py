"""The step between neighbouring readings, estimated from the data.

A sensor reports whole multiples of a step (plus an offset if a calibration was added).
The search needs the step to tell movement from flicker: a block whose magnitude varies by
less than three steps looks the same as any other still block.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

TOP_GAPS = 5  # the most common gaps between distinct readings are the candidates,
MAX_DIVISOR = 8  # each divided by 1 to 8, since a common gap can be several steps wide
GAP_DIGITS = 4  # gaps that agree to 4 digits are one gap
SAME = 1e-3  # candidates closer than this are one candidate
ON_STEP = 0.05  # a reading this close to a multiple, in steps, is on it


@dataclass
class Profile:
    """What the search needs to know about one whole recording."""

    lo: np.ndarray  # smallest reading per channel
    hi: np.ndarray  # largest reading per channel
    step: float  # the coarsest channel's step, so three steps is never too loose


def candidate_steps(u: np.ndarray) -> list[float]:
    """Candidate steps from sorted distinct readings."""
    gaps = np.diff(u)
    gaps = gaps[gaps > 0]
    if gaps.size == 0:
        return []
    e = np.floor(np.log10(gaps))
    mantissa = np.rint(gaps / 10.0**e * 10 ** (GAP_DIGITS - 1)).astype(np.int64)
    key = e.astype(np.int64) * 10 ** (GAP_DIGITS + 2) + mantissa
    _, group, counts = np.unique(key, return_inverse=True, return_counts=True)
    # a gap that is rarer than the fifth most common one cannot be among them, and with readings
    # that hardly repeat there are thousands of those
    often = np.flatnonzero(counts >= np.sort(counts)[-TOP_GAPS:][0])
    common = sorted((-counts[g], float(np.median(gaps[group == g]))) for g in often)
    steps: list[float] = []
    for _, gap in common[:TOP_GAPS]:
        for finer in (gap / m for m in range(1, MAX_DIVISOR + 1)):
            if not any(abs(finer / step - 1) <= SAME for step in steps):
                steps.append(finer)
    return steps


def fit_step(u: np.ndarray, q: float) -> tuple[float, float]:
    """Refit a rough step and its offset to the distinct readings, u = k q + c.

    Readings that sit off the multiples are left out: a wide cut first, because an error in
    the rough step adds up over thousands of multiples, then ``ON_STEP``.
    """
    turns = u / q
    angle = 2 * np.pi * (turns - np.rint(turns))
    c = q * float(np.arctan2(np.sin(angle).mean(), np.cos(angle).mean())) / (2 * np.pi)
    before = np.zeros(u.size, dtype=bool)
    for width in (0.25, *[ON_STEP] * 5):
        multiple = np.rint((u - c) / q)
        on = np.abs((u - c) / q - multiple) <= width
        if np.array_equal(on, before) or on.sum() < 2 or np.ptp(multiple[on]) == 0:
            break
        design = np.column_stack([multiple[on], np.ones(int(on.sum()))])
        q, c = map(float, np.linalg.lstsq(design, u[on], rcond=None)[0])
        before = on
    return q, c


def _fraction_on(v: np.ndarray, q: float, c: float, m: int = 1) -> float:
    """Share of the readings that sit on k q / m + c."""
    r = (v - c) / q * m
    return float(np.mean(np.abs(r - np.rint(r)) <= ON_STEP))


def estimate_step(x: np.ndarray) -> tuple[float, float]:
    """Step and offset of one channel: the coarsest candidate that holds over half the readings.

    On twice the true step the readings split into even and odd multiples, so about half
    of them can sit there by luck. A candidate therefore has to beat the midpoint between
    all of them (1) and luck (1/m) when compared with a step m times finer. If none does,
    the candidate holding the most readings is the best there is.
    """
    v = x[np.isfinite(x)]
    u = np.unique(v)
    if u.size < 2:
        return 0.0, float(u[0]) if u.size else 0.0
    fits = []
    for candidate in candidate_steps(u):
        q, c = fit_step(u, candidate)
        if np.isfinite(q) and q > 0:
            fits.append((q, c, _fraction_on(v, q, c)))
    if not fits:
        return 0.0, 0.0
    fits.sort(key=lambda f: -f[0])
    for q, c, share in fits:
        if share > 0.5 and all(
            share >= (1 + 1 / m) / 2 * _fraction_on(v, q, c, m) for m in range(2, MAX_DIVISOR + 1)
        ):
            return q, c
    q, c, _ = max(fits, key=lambda f: (f[2], f[0]))
    return q, c


def profile_all(values: Sequence[np.ndarray]) -> list[Profile]:
    """One step per channel for all recordings together, estimated on the pooled readings.

    A recording with under half its rows on the shared step comes from another sensor or
    another setting, and gets a step of its own.
    """
    pooled = np.concatenate(values)
    channels = range(pooled.shape[1])
    shared = np.array([estimate_step(pooled[:, j]) for j in channels])
    out = []
    for a in values:
        with np.errstate(invalid="ignore", divide="ignore"):
            r = (a - shared[:, 1]) / shared[:, 0]
            on = (np.abs(r - np.rint(r)) <= ON_STEP).all(axis=1)
        steps = shared
        if on.mean() < 0.5 and len(values) > 1:  # a single recording would get the same step again
            steps = np.array([estimate_step(a[:, j]) for j in channels])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # a channel can be all NaN
            out.append(
                Profile(np.nanmin(a, axis=0), np.nanmax(a, axis=0), float(steps[:, 0].max()))
            )
    return out
