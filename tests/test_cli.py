import re
import runpy
import shlex
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sensor_duplicate_finder.cli import main

ROOT = Path(__file__).resolve().parents[1]


def put_file(folder, name, x):
    folder.mkdir(exist_ok=True)
    pd.DataFrame(x, columns=["x", "y", "z"]).to_csv(folder / name, index=False)


def wandering(rows, seed):
    return np.random.default_rng(seed).integers(-400, 400, size=(rows, 3)) / 100


def test_the_example_in_the_readme(tmp_path, monkeypatch, capsys):
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    commands = re.search(r"```bash\n(python examples/.*?)```", text, re.S)[1].replace("\\\n", "")
    make, search = map(shlex.split, commands.strip().splitlines())
    monkeypatch.chdir(tmp_path)
    runpy.run_path(str(ROOT / make[1]))["main"](Path(make[2]))
    assert main(search[1:]) == 0
    shown = re.search(r"```text\n(.*?)```", text, re.S)[1]
    out = capsys.readouterr().out
    assert [s.rstrip() for s in out.splitlines()] == [s.rstrip() for s in shown.splitlines()]
    table = pd.read_csv("copies.csv")
    assert table[
        ["file_a", "first_a", "last_a", "file_b", "first_b", "last_b"]
    ].values.tolist() == [
        ["subject1_walk.csv", 2001, 2300, "subject2_walk.csv", 401, 700],
        ["subject3_walk.csv", 101, 220, "subject3_walk.csv", 2501, 2620],
    ]


def call(tmp_path, *extra):
    out = tmp_path / "out.csv"
    return main(
        [str(tmp_path / "in"), "--columns", "x,y,z", "--min-rows", "32", "--out", str(out), *extra]
    )


def test_no_copy_still_prints_the_share_and_writes_an_empty_table(tmp_path, capsys):
    a = wandering(900, 0)
    a[100:500] = a[100]
    put_file(tmp_path / "in", "a.csv", a)
    put_file(tmp_path / "in", "b.csv", wandering(900, 1))
    put_file(tmp_path / "in", "c.csv", wandering(20, 2))
    assert call(tmp_path) == 0
    out = capsys.readouterr().out
    assert "Recordings: 3, files: 3, rows: 1,820\n" in out
    assert "Recordings shorter than 32 rows, not searched: 1\n" in out
    assert "5 of 5 found inside one recording, 5 of 5 found between two files" in out
    unusable, starts, share = re.search(
        r"start a copy: ([\d,]+) of ([\d,]+) places \((.*)%\)", out
    ).groups()
    assert starts == "1,738" and 369 <= int(unusable) < 400
    assert float(share) == round(100 * int(unusable) / 1738, 1)
    assert "Copies of 32 rows or more in the rest: none\n" in out
    assert (tmp_path / "out.csv").read_text().splitlines() == [
        "rows,relation,file_a,first_a,last_a,file_b,first_b,last_b,still"
    ]


def test_one_file_says_what_could_not_be_planted(tmp_path, capsys):
    put_file(tmp_path / "in", "a.csv", wandering(900, 0))
    assert call(tmp_path) == 0
    out = capsys.readouterr().out
    assert "5 of 5 found inside one recording, 0 of 0 found between two files (5 more did" in out


def test_no_result_without_a_working_check(tmp_path, capsys):
    put_file(tmp_path / "in", "a.csv", np.ones((900, 3)))
    assert call(tmp_path) == 1
    assert "no copy could be planted" in capsys.readouterr().err
    assert not (tmp_path / "out.csv").exists()


def test_no_result_when_a_planted_copy_is_missed(tmp_path, capsys):
    # the second sensor's step is wider than the whole range of the first one, so a piece of
    # the first looks still among the readings of the second
    put_file(tmp_path / "in", "a.csv", wandering(900, 0))
    put_file(tmp_path / "in", "b.csv", wandering(900, 1) * 1370.51)
    assert call(tmp_path) == 1
    assert "missed copies planted" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        (["--min-rows", "7"], "8 or more"),
        (["--pattern", "*.txt"], "no rows in files named *.txt"),
        (["--time", "t"], "a.csv: "),
    ],
)
def test_wrong_input_gives_one_line(tmp_path, capsys, extra, message):
    put_file(tmp_path / "in", "a.csv", wandering(900, 0))
    assert call(tmp_path, *extra) == 1
    err = capsys.readouterr().err
    assert message in err and err.count("\n") == 1


def test_tabs_no_header_and_a_person_column(tmp_path, monkeypatch, capsys):
    x = np.concatenate([wandering(600, 0), wandering(600, 1)])
    x[900:950] = x[100:150]
    person = np.repeat(["p1", "p2"], 600)
    (tmp_path / "log.txt").write_text(
        "".join(f"{p}\t{a}\t{b}\t{c}\tnote\n" for p, (a, b, c) in zip(person, x, strict=True))
    )
    monkeypatch.chdir(tmp_path)
    options = "--pattern *.txt --sep tab --no-header --columns 2,3,4 --person 1 --min-rows 32"
    assert main([".", *options.split()]) == 0
    assert "Recordings: 2, files: 1, people: 2, rows: 1,200\n" in capsys.readouterr().out
    assert Path("copies.csv").read_text().splitlines() == [
        "rows,relation,file_a,first_a,last_a,file_b,first_b,last_b,person_a,person_b,still",
        "50,different people,log.txt,101,150,log.txt,901,950,p1,p2,False",
    ]


def test_a_missing_output_folder_stops_before_the_search(tmp_path, capsys):
    put_file(tmp_path / "in", "a.csv", np.ones((900, 3)))  # a search would stop with another error
    assert call(tmp_path, "--out", str(tmp_path / "none" / "out.csv")) == 1
    err = capsys.readouterr().err
    assert "there is no folder" in err and err.count("\n") == 1


def test_an_existing_file_is_not_overwritten(tmp_path, capsys):
    put_file(tmp_path / "in", "a.csv", wandering(900, 0))
    (tmp_path / "out.csv").write_text("mine")
    assert call(tmp_path) == 1
    assert (tmp_path / "out.csv").read_text() == "mine"
