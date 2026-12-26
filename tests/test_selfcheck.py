from types import SimpleNamespace

import numpy as np
import pytest

from sensor_duplicate_finder import selfcheck


def wandering(rows, seed):
    return np.random.default_rng(seed).integers(-400, 400, size=(rows, 3)) * 0.01


def kinds(plants):
    return [p.kind for p in plants]


@pytest.mark.parametrize("recordings", [3, 20])
def test_ten_copies_are_planted_and_found(recordings):
    values = [wandering(1500, i) for i in range(recordings)]
    keep = [v.copy() for v in values]
    owners = [i // 2 for i in range(recordings)]
    got = selfcheck.rehearse(values, owners, 32)
    assert sorted(kinds(got)) == ["between"] * 5 + ["within"] * 5
    assert all(p.found for p in got)
    for p in got:
        assert 32 <= p.rows <= 128
        if p.kind == "within":
            assert p.a == p.b and abs(p.a_row - p.b_row) >= p.rows + 32
        else:
            assert owners[p.a] != owners[p.b]
    # the recordings themselves stay as they were
    assert all(np.array_equal(v, k) for v, k in zip(values, keep, strict=True))


def test_one_owner_leaves_only_copies_within_a_recording():
    got = selfcheck.rehearse([wandering(1500, 0), wandering(1500, 1)], ["x", "x"], 32)
    assert kinds(got) == ["within"] * 5


def test_nothing_can_be_planted_in_still_or_short_recordings():
    assert selfcheck.rehearse([np.ones((900, 3)), np.zeros((900, 3))], [0, 1], 32) == []
    assert selfcheck.rehearse([wandering(31, 0), wandering(31, 1)], [0, 1], 32) == []


def test_a_search_that_loses_or_shortens_copies_is_caught(monkeypatch):
    values = [wandering(1500, i) for i in range(20)]
    real = selfcheck.find_duplicates

    def shortened(recordings, min_rows):
        return SimpleNamespace(copies=real(recordings, min_rows).copies - [0, 0, 0, 0, 1])

    monkeypatch.setattr(selfcheck, "find_duplicates", shortened)
    assert not any(p.found for p in selfcheck.rehearse(values, range(20), 32))


def test_the_answer_follows_equal_rows_beyond_the_piece():
    a, b = wandering(100, 0), wandering(100, 1)
    b[50:80] = a[20:50]
    piece = selfcheck.Planted("between", 0, 25, 1, 55, 10)
    assert selfcheck._answer(piece, a, b) == (0, 20, 1, 50, 30)
    # the earlier recording comes first, whichever way the piece was copied
    piece = selfcheck.Planted("between", 1, 55, 0, 25, 10)
    assert selfcheck._answer(piece, b, a) == (0, 20, 1, 50, 30)
