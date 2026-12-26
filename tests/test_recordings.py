import numpy as np
import pytest

from sensor_duplicate_finder.matching import find_duplicates
from sensor_duplicate_finder.recordings import Recording, cut, read_folder, table_rows


def test_cut():
    assert cut(np.array(list("aabba"))) == [(0, 2), (2, 4), (4, 5)]
    assert cut(np.zeros(3)) == [(0, 3)]
    assert cut(np.zeros(0)) == []


def put_file(folder, name, text):
    path = folder / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def test_files_are_cut_where_the_person_changes(tmp_path):
    put_file(
        tmp_path, "b/log.csv", "who, t, x, note\n01, 5, 0.1, a\n01, 6, 0.30000000000000004, b\n"
    )
    put_file(tmp_path, "a.csv", "t,x,who\n1,1,01\n2,,01\n3,3,2\n4,4,01\n")
    put_file(tmp_path, "empty.csv", "t,x,who\n")
    put_file(tmp_path, "readme.txt", "not a recording")
    r = read_folder(tmp_path, ["x"], time="t", person="who")
    assert [(x.file, x.person, x.first_row) for x in r] == [
        ("a.csv", "01", 0),
        ("a.csv", "2", 2),
        ("a.csv", "01", 3),
        ("b/log.csv", "01", 0),
    ]
    np.testing.assert_array_equal(r[0].values, [[1], [np.nan]])
    np.testing.assert_array_equal(r[0].time, [1, 2])
    assert r[3].values[1, 0] == 0.1 + 0.2  # read to the last bit


def test_values_are_read_to_the_last_bit(tmp_path):
    rng = np.random.default_rng(0)
    digits = rng.integers(1, 18, 5000)
    text = [f"{v:.{k}f}" for v, k in zip(rng.normal(0, 10, 5000), digits, strict=True)]
    put_file(tmp_path, "a.csv", "\n".join(["x", *text]) + "\n")
    (r,) = read_folder(tmp_path, ["x"])
    assert r.values[:, 0].tolist() == [float(v) for v in text]


def test_person_from_the_name_and_files_without_a_header(tmp_path):
    put_file(tmp_path, "s07/walk.csv", "0\t1\t2\n1\t3\t4\n")
    (r,) = read_folder(tmp_path, [1, 2], person_from_name=r"s(\d+)/", sep="\t", header=False)
    assert (r.file, r.person, r.time) == ("s07/walk.csv", "07", None)
    np.testing.assert_array_equal(r.values, [[1, 2], [3, 4]])
    with pytest.raises(ValueError, match=r"walk\.csv: no person in the name"):
        read_folder(tmp_path, [1, 2], person_from_name="p[0-9]")


@pytest.mark.parametrize("text", ["t,y\n1,2\n", "t,x\n1,two\n", ""])
def test_a_file_that_does_not_fit_is_named(tmp_path, text):
    put_file(tmp_path, "odd.csv", text)
    with pytest.raises(ValueError, match=r"odd\.csv: "):
        read_folder(tmp_path, ["x"])


@pytest.mark.parametrize("first", [0, 0.5])  # row names 0, 1, 2 look like no row names at all
@pytest.mark.parametrize("longer", [(0, 1, 2), (0,), (2,)])
def test_rows_longer_than_the_header_are_refused(tmp_path, first, longer):
    rows = [f"{first + i},1.5,2.5,9" + "," * (i in longer) for i in range(3)]
    put_file(tmp_path, "odd.csv", "\n".join(["t,x,y,note", *rows]) + "\n")
    with pytest.raises(ValueError, match=r"odd\.csv: .*Expected 4 fields in line \d, saw 5$"):
        read_folder(tmp_path, ["x", "y"], time="t")


@pytest.mark.parametrize("header", [True, False])
def test_rows_that_all_end_in_the_separator(tmp_path, header):
    lines = ["t,x,y,"] * header + ["1,2,3,", "4,5,6,"]
    put_file(tmp_path, "a.csv", "\n".join(lines) + "\n")
    (r,) = read_folder(tmp_path, ["x", "y"] if header else [1, 2], header=header)
    np.testing.assert_array_equal(r.values, [[2, 3], [5, 6]])


def test_a_missing_column_is_named(tmp_path):
    put_file(tmp_path, "odd.csv", "t,x\n1,2\n")
    with pytest.raises(ValueError, match=r"odd\.csv: no column y, z$"):
        read_folder(tmp_path, ["x", "y"], time="z")
    with pytest.raises(ValueError, match=r"odd\.csv: only 2 columns$"):
        read_folder(tmp_path, [1, 2], header=False)


@pytest.mark.parametrize("blank", ["", "  ", '""'])
def test_rows_without_a_person_are_refused(tmp_path, blank):
    put_file(tmp_path, "odd.csv", f"who,x\n01,1\n{blank},2\n")
    with pytest.raises(ValueError, match=r"odd\.csv: rows without a person in column who$"):
        read_folder(tmp_path, ["x"], person="who")


def test_odd_characters_in_a_note_do_no_harm(tmp_path):
    (tmp_path / "a.csv").write_bytes(b"who,x,note\nM\xfcller,1,caf\xe9\nM\xf6ller,2,7\n")
    r = read_folder(tmp_path, ["x"], person="who")
    assert [(x.person, x.values.item()) for x in r] == [("M\\xfcller", 1), ("M\\xf6ller", 2)]


def test_what_each_copy_is():
    rng = np.random.default_rng(0)
    x = [rng.integers(-400, 400, size=(200, 3)) * 0.01 for _ in range(4)]
    x[1][50:90] = x[0][10:50]
    x[2][50:91] = x[0][100:141]
    x[3][50:92] = x[0][150:192]
    t = np.arange(200)
    recs = [
        Recording("one.csv", x[0], t, "A"),
        Recording("one.csv", x[1], t + 0, "A", first_row=500),
        Recording("two.csv", x[2], t + 50, "A"),
        Recording("one.csv", x[3], t, "B", first_row=700),
    ]
    rows = table_rows(recs, find_duplicates(x, 32), 32)
    assert [(r["rows"], r["relation"], r["same_time"], r["still"]) for r in rows] == [
        (40, "same file", False, False),
        (41, "same person", True, False),
        (42, "different people", False, False),
    ]
    assert [(r["first_a"], r["last_a"], r["first_b"], r["last_b"]) for r in rows] == [
        (11, 50, 551, 590),
        (101, 141, 51, 91),
        (151, 192, 751, 792),
    ]
    for r in recs:
        r.person = r.time = None
    rows = table_rows(recs, find_duplicates(x, 32), 32)
    assert [r["relation"] for r in rows] == ["same file", "different files", "same file"]
    assert "same_time" not in rows[0]


def test_a_copy_that_is_mostly_stuck_is_marked():
    rng = np.random.default_rng(0)
    x = [rng.integers(-400, 400, size=(2000, 3)) * 0.01 for _ in range(2)]
    x[0][108:1100] = x[0][108]
    x[1][100:1100] = x[0][100:1100]
    (row,) = table_rows(
        [Recording(f, v) for f, v in zip("ab", x, strict=True)], find_duplicates(x, 32), 32
    )
    assert row["rows"] == 1000
    assert row["still"]  # 9 distinct rows
