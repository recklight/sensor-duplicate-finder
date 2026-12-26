import itertools

import numpy as np
import pytest

from sensor_duplicate_finder import find_duplicates, matching
from sensor_duplicate_finder.resolution import Profile, candidate_steps, estimate_step, profile_all

STEP = 9.80665 / 512


def wandering(rows, seed):
    """Three axes on a 512-steps-per-g grid that never stand still."""
    return np.random.default_rng(seed).integers(-400, 400, size=(rows, 3)) * STEP


def found(recordings, min_rows):
    return find_duplicates(recordings, min_rows).copies.tolist()


def test_copy_between_recordings_at_any_offset():
    a, b = wandering(1000, 0), wandering(800, 1)
    b[317:417] = a[123:223]
    assert found([a, b], 32) == [[0, 123, 1, 317, 100]]


def test_copy_inside_one_recording():
    a = wandering(1000, 0)
    a[700:750] = a[101:151]
    assert found([a], 32) == [[0, 101, 0, 700, 50]]


def test_three_copies_give_three_pairs():
    a, b = wandering(500, 0), wandering(500, 1)
    a[300:340] = b[200:240] = a[10:50]
    assert found([a, b], 32) == [[0, 10, 0, 300, 40], [0, 10, 1, 200, 40], [0, 300, 1, 200, 40]]


def test_whole_recordings():
    a = wandering(300, 0)
    assert found([a, wandering(200, 1), a.copy()], 50) == [[0, 0, 2, 0, 300]]


def test_a_still_middle_does_not_cut_a_copy_and_a_still_copy_is_not_reported():
    a, b = wandering(1000, 0), wandering(1000, 1)
    a[240:500] = a[240]
    b[100:500] = a[200:600]
    b[700:800] = a[300:400]  # still from end to end
    assert found([a, b], 32) == [[0, 200, 1, 100, 400]]


def test_one_changed_bit_ends_a_copy():
    a, b = wandering(500, 0), wandering(500, 1)
    b[100:200] = a[100:200]
    b[150, 2] = np.nextafter(b[150, 2], 9)
    assert found([a, b], 32) == [[0, 100, 1, 100, 50], [0, 151, 1, 151, 49]]
    assert found([a, b], 51) == []


def test_negative_zero_and_nan_compare_equal():
    a, b = wandering(300, 0), wandering(300, 1)
    a[60, 0], a[190] = 0.0, np.nan
    b[50:250] = a[50:250]
    b[60, 0] = -0.0
    assert found([a, b], 32) == [[0, 50, 1, 50, 200]]


def test_a_repeating_movement_is_no_copy_of_itself_below_one_block():
    period = wandering(20, 0)
    a = np.concatenate([wandering(100, 1), np.tile(period, (4, 1)), wandering(100, 2)])
    # 80 rows with a period of 20: a block of 50 always overlaps its own repetition,
    # one of 32 is clear of it after two periods
    assert found([a], 50) == []
    assert found([a], 32) == [[0, 100, 0, 140, 40]]


def test_equal_hashes_with_different_values_are_thrown_out(monkeypatch):
    a, b = wandering(90, 0), wandering(80, 1)
    b[20:60] = a[33:73]
    monkeypatch.setattr(matching, "_fingerprints", lambda x, n: np.zeros(len(x) - n + 1, np.uint64))
    assert found([a, b], 32) == [[0, 33, 1, 20, 40]]


def usable_by_hand(a, n, profile):
    out = []
    for i in range(len(a) - n + 1):
        x = a[i : i + n]
        at_edge = (x == profile.lo) | (x == profile.hi)
        out.append(
            not np.isnan(x).any()
            and all(len(set(column)) >= 3 for column in x.T.tolist())
            and np.sqrt((x**2).sum(axis=1)).std() >= 3 * profile.step
            and bool((at_edge.sum(axis=0) * 2 <= n).all())
        )
    return out


def test_usable_starts_match_the_rule_written_out():
    a = wandering(600, 0)
    a[100:180, 1] = a[100, 1]  # one stuck axis
    a[250:300] = np.round(a[250:300] / 100, 2)  # nearly still
    a[400:440, 0] = a[:, 0].max()  # saturated
    a[500] = np.nan
    (profile,) = profile_all([a])
    got = matching.usable_starts(a, 32, profile)
    assert got.tolist() == usable_by_hand(a, 32, profile)
    assert 0 < got.sum() < got.size


def copies_by_hand(recs, n):
    """Every longest run of equal rows, one diagonal at a time, with a usable start in it."""
    profiles = profile_all(recs)
    usable = [matching.usable_starts(a, n, i) for a, i in zip(recs, profiles, strict=True)]
    runs = []
    for ra, A in enumerate(recs):
        for rb, B in enumerate(recs[ra:], start=ra):
            equal = (A[:, None] == B[None]).all(axis=2)
            both = usable[ra][:, None] & usable[rb][None]
            for shift in range(n if ra == rb else 1 - len(A), len(B)):
                a, at = max(0, -shift), 0
                start_ok = both.diagonal(shift)
                for same, run in itertools.groupby(equal.diagonal(shift)):
                    rows = len(list(run))
                    if same and rows >= n and start_ok[at : at + rows - n + 1].any():
                        runs.append((ra, a + at, rb, a + at + shift, rows))
                    at += rows

    def inside(r, s):
        return (
            r != s
            and (r[0], r[2]) == (s[0], s[2])
            and s[1] <= r[1] <= r[1] + r[4] <= s[1] + s[4]
            and s[3] <= r[3] <= r[3] + r[4] <= s[3] + s[4]
        )

    return sorted(list(r) for r in runs if not any(inside(r, s) for s in runs))


@pytest.mark.parametrize("seed", range(5))
def test_search_agrees_with_comparing_everything(seed):
    # recordings glued together from a few pieces, so copies overlap, touch and repeat
    rng = np.random.default_rng(seed)
    pieces = [wandering(int(rng.integers(6, 30)), 100 * seed + k) for k in range(5)]
    pieces.append(np.repeat(pieces[0][:1], 15, axis=0))
    recs = [np.concatenate([pieces[k] for k in rng.integers(0, 6, size=7)]) for _ in range(4)]
    got = found(recs, 12)
    assert got == copies_by_hand(recs, 12)
    assert len(got) > 10


def test_step_and_offset():
    x = np.random.default_rng(0).integers(-900, 900, size=4000) * STEP + 0.0071
    q, c = estimate_step(x)
    assert q == pytest.approx(STEP, rel=1e-9)
    assert (c - 0.0071) / STEP == pytest.approx(round((c - 0.0071) / STEP), abs=1e-6)


def candidates_by_hand(u):
    """The rule written out, with the median of every gap."""
    gaps = [g for g in np.diff(u) if g > 0]
    groups = {}
    for g in gaps:
        e = np.floor(np.log10(g))
        groups.setdefault((e, np.rint(g / 10.0**e * 1000)), []).append(g)
    common = sorted((-len(g), float(np.median(g))) for g in groups.values())[:5]
    steps = []
    for _, gap in common:
        finer = [gap / m for m in range(1, 9)]
        steps += [q for q in finer if all(abs(q / other - 1) > 1e-3 for other in steps)]
    return steps


@pytest.mark.parametrize("seed", range(6))
def test_candidate_steps_match_the_rule_written_out(seed):
    # from a clean grid to readings that never repeat, where many gaps are equally common
    rng = np.random.default_rng(seed)
    x = rng.integers(-300, 300, size=400) * STEP + rng.normal(0, [0, 1e-4, 1][seed % 3], 400)
    u = np.unique(x[: [3, 400][seed // 3]])
    assert candidate_steps(u) == candidates_by_hand(u)


def test_a_recording_from_another_sensor_gets_its_own_step():
    profiles = profile_all([wandering(900, 0), wandering(900, 1), wandering(300, 2) * 1.37])
    steps = [i.step / STEP for i in profiles]
    assert steps == pytest.approx([1, 1, 1.37], rel=1e-4)


def test_counts_of_starts():
    a = wandering(300, 0)
    a[100:200] = a[100]
    r = find_duplicates([a, wandering(20, 1)], 32)
    assert r.starts == 269
    by_hand = usable_by_hand(a, 32, Profile(a.min(axis=0), a.max(axis=0), STEP))
    assert r.unusable == 269 - sum(by_hand)
