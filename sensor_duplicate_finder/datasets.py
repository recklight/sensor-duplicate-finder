"""The seven public datasets of the results table, and what a copy in them means.

A reader yields the accelerometer recordings of one dataset in a fixed order, so the first
side of a copy is always the same one. It looks for its files by name, anywhere below the
folder the archive was unpacked to.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .recordings import Recording, cut, exact_csv

XYZ = ["x", "y", "z"]


def _named(root: Path, pattern: str) -> list[tuple[Path, tuple]]:
    """Files whose whole name matches ``pattern``, each with its groups, numbers as int."""
    out = []
    for path in sorted(Path(root).rglob("*")):
        if m := re.fullmatch(pattern, path.name):
            out.append((path, tuple(int(g) if g.isdigit() else g for g in m.groups())))
    if not out:
        raise ValueError(f"no file named {pattern} below {root}; see results/datasets.csv")
    return out


def _milliseconds(seconds: np.ndarray) -> np.ndarray:
    return np.rint(np.asarray(seconds, dtype=np.float64) * 1000).astype(np.int64)


def _complete(values: np.ndarray, columns: int, path: Path) -> np.ndarray:
    """``values`` as they are, if no column and no reading is missing."""
    if values.shape[1] != columns or np.isnan(values).any():
        raise ValueError(f"{path}: expected {columns} filled columns")
    return values


def read_wisdm(root: Path, device: str) -> Iterator[Recording]:
    """WISDM 2019, ``device`` phone or watch: a recording ends where the activity code changes."""
    for path, (person,) in _named(root, rf"data_(\d+)_accel_{device}\.txt"):
        table = exact_csv(
            path,
            header=None,
            index_col=False,
            names=["who", "activity", "ns", *XYZ],
            dtype={"ns": np.int64},
            converters={"z": lambda field: float(field.rstrip(";"))},  # lines end in ;
        )
        if set(table["who"]) != {person}:
            raise ValueError(f"{path}: rows of another person")
        values = _complete(table[XYZ].to_numpy(np.float64), 3, path)
        time, activity = table["ns"].to_numpy(), table["activity"].to_numpy()
        for start, end in cut(activity):
            yield Recording(
                path.name, values[start:end], time[start:end], person, start, activity[start]
            )


def read_umafall(root: Path, device: str) -> Iterator[Recording]:
    """UMAFall, ``device`` phone or SensorTag: one recording per trial and sensor node."""
    trials = _named(root, r"UMAFall_Subject_(\d+)_((?:ADL|Fall)_.+)_(\d+)_[\d-]+_[\d-]+\.csv")
    for path, (person, move, _) in sorted(trials, key=lambda trial: (trial[1], trial[0])):
        lines = [line.strip() for line in path.read_text(encoding="latin-1").splitlines()]
        nodes = {}
        for line in lines:
            # the header has one line per node: address; number; place; model
            match [field.strip() for field in line.lstrip("%").split(";")]:
                case [_, number, place, model] if line.startswith("%") and number.isdigit():
                    nodes[int(number)] = (place, model)
        # ms, sample number, x, y, z, kind of sensor, node
        table = np.loadtxt(
            [line for line in lines if line and line[0] != "%"], delimiter=";", ndmin=2
        )
        kind, node = _complete(table, 7, path)[:, 5:].T
        if missing := set(node) - set(nodes):
            raise ValueError(f"{path}: the header does not list node {missing}")
        for number in sorted(nodes):
            place, model = nodes[number]
            mine = table[(kind == 0) & (node == number)]  # 0 is the accelerometer
            if len(mine) and ("SensorTag" in model) == (device == "SensorTag"):
                # the nodes take turns in the file, so a row number counts one node's rows
                time = mine[:, 0].astype(np.int64)
                yield Recording(path.name, mine[:, 2:5], time, person, 0, f"{move} {place}")


def read_hapt(root: Path) -> Iterator[Recording]:
    """HAPT: one recording per experiment, without time stamps."""
    experiments = _named(root, r"acc_exp(\d+)_user(\d+)\.txt")
    for path, (_, person) in sorted(experiments, key=lambda e: e[1][::-1]):
        yield Recording(path.name, _complete(np.loadtxt(path, ndmin=2), 3, path), None, person)


def read_mhealth(root: Path) -> Iterator[Recording]:
    """MHEALTH: three recordings per person, one from each sensor, without time stamps."""
    for path, (person,) in sorted(
        _named(root, r"mHealth_subject(\d+)\.log"), key=lambda log: log[1]
    ):
        table = _complete(exact_csv(path, sep="\t", header=None).to_numpy(np.float64), 24, path)
        for place, first in (("chest", 0), ("left ankle", 5), ("right lower arm", 14)):
            values = table[:, first : first + 3].copy()  # so that the whole table can go
            yield Recording(path.name, values, None, person, 0, place)


def read_weda_fall(root: Path) -> Iterator[Recording]:
    """WEDA-FALL: one recording per trial, at the 50 Hz the watch recorded at.

    The folders with other rates are resampled from this one, and the ``vertical_accel``
    files hold the same signal turned upright, so both would only repeat it.
    """
    trials = [
        (person, path.parent.name, number, path)
        for path, (person, number) in _named(root, r"U(\d+)_R(\d+)_accel\.csv")
        if path.parts[-3] == "50Hz"
    ]
    for person, move, _, path in sorted(trials):
        table = exact_csv(path)
        values = table[[f"accel_{axis}_list" for axis in XYZ]].to_numpy(np.float64)
        time = _milliseconds(table["accel_time_list"])
        yield Recording(f"{move}/{path.name}", values, time, person, 0, move)


def read_pamap2(root: Path, first_column: int) -> Iterator[Recording]:
    """PAMAP2: one recording per file, from the 16 g accelerometer in three columns.

    Rows lost on the radio link stay in as NaN.
    """
    files = [(*n, p.parent.name, p) for p, n in _named(root, r"subject(\d+)\.dat")]
    # a person's Protocol file before the Optional one
    for person, part, path in sorted(files, key=lambda f: (f[0], f[1] != "Protocol")):
        columns = list(range(first_column, first_column + 3))
        table = exact_csv(path, sep=" ", header=None, usecols=[0, *columns])
        values = table[columns].to_numpy(np.float64)
        yield Recording(f"{part}/{path.name}", values, _milliseconds(table[0]), person)


def read_hhar(
    root: Path, device: str, model: str, people: str = "abcdefghi"
) -> Iterator[Recording]:
    """HHAR, one model: a recording ends where the person or the unit of the model changes.

    ``device`` is Phones or Watch. The files are too long to hold in memory, so they are
    read in pieces, and of each piece only the rows of the wanted model and people stay.
    """
    ((path, _),) = _named(root, f"{device}_accelerometer\\.csv")
    # a number per person and unit instead of two strings, for the same reason
    source = {f"{who}{model}_{unit}": (who, unit) for who in people for unit in (1, 2)}
    code = {name: i for i, name in enumerate(source)}
    pieces = []
    for table in exact_csv(
        path,
        chunksize=500_000,
        dtype={"Creation_Time": np.int64} | dict.fromkeys(["User", "Model", "Device"], str),
        usecols=["Creation_Time", *XYZ, "User", "Model", "Device"],
    ):
        table = table[(table["Model"] == model) & table["User"].isin(list(people))]
        number = (table["User"] + table["Device"]).map(code).to_numpy(np.int64)
        values = _complete(table[XYZ].to_numpy(np.float64), 3, path)
        pieces.append((values, table["Creation_Time"].to_numpy(), number, table.index.to_numpy()))
    values, time, number, row = map(np.concatenate, zip(*pieces, strict=True))
    del pieces
    names = list(source.values())
    for start, end in cut(number):
        who, unit = names[number[start]]
        part = slice(start, end)
        yield Recording(
            path.name, values[part], time[part], who, int(row[start]), f"{model}_{unit}"
        )


@dataclass(frozen=True)
class Comparison:
    """Recordings that are compared with each other and with nothing else."""

    dataset: str
    min_rows: int  # one second at the sampling rate, and at least 32
    reader: Callable[..., Iterator[Recording]]
    options: tuple = ()
    # "real", "from zero" when every file starts again, or "none": what equal stamps can tell
    stamps: str = "real"

    def recordings(self, data: Path) -> list[Recording]:
        return list(self.reader(Path(data) / self.dataset, *self.options))


COMPARISONS = {
    # WISDM states 20 Hz, but some of its devices ran at 50 Hz, where 32 rows are 0.64 s
    "wisdm_phone": Comparison("wisdm", 32, read_wisdm, ("phone",)),
    "wisdm_watch": Comparison("wisdm", 32, read_wisdm, ("watch",)),
    "umafall_phone": Comparison("umafall", 200, read_umafall, ("phone",)),
    "umafall_sensortag": Comparison("umafall", 32, read_umafall, ("SensorTag",)),
    "hapt": Comparison("hapt", 50, read_hapt, stamps="none"),
    "mhealth": Comparison("mhealth", 50, read_mhealth, stamps="none"),
    "weda_fall": Comparison("weda-fall", 50, read_weda_fall, stamps="from zero"),
    "pamap2_hand": Comparison("pamap2", 100, read_pamap2, (4,), "from zero"),
    "pamap2_chest": Comparison("pamap2", 100, read_pamap2, (21,), "from zero"),
    "pamap2_ankle": Comparison("pamap2", 100, read_pamap2, (38,), "from zero"),
    # for HHAR the rate is the median step between the time stamps of each model
    "hhar_s3": Comparison("hhar", 100, read_hhar, ("Phones", "s3")),
    "hhar_s3mini": Comparison("hhar", 100, read_hhar, ("Phones", "s3mini")),
    "hhar_splus": Comparison("hhar", 50, read_hhar, ("Phones", "samsungold")),
    "hhar_gear": Comparison("hhar", 100, read_hhar, ("Watch", "gear")),
    "hhar_lgwatch": Comparison("hhar", 200, read_hhar, ("Watch", "lgwatch")),
    # two thirds of the Nexus 4 rows already take about 800 MB, so they are searched in three
    # parts, and any two of the nine people meet in at least one of them
    "hhar_nexus4_abcdef": Comparison("hhar", 200, read_hhar, ("Phones", "nexus4", "abcdef")),
    "hhar_nexus4_abcghi": Comparison("hhar", 200, read_hhar, ("Phones", "nexus4", "abcghi")),
    "hhar_nexus4_defghi": Comparison("hhar", 200, read_hhar, ("Phones", "nexus4", "defghi")),
}


def outcome(copy: dict, stamps: str) -> str:
    """Sort a row of the copies table into found, same moment, unclear or still.

    A copy that shares its time stamps is one moment stored twice, which is a filing
    mistake and not a second recording. Between two people it counts as found all the same.
    Within one person the stamps have to tell, and without real ones it stays unclear.
    """
    comparable = stamps == "real" or (stamps == "from zero" and copy["file_a"] == copy["file_b"])
    if copy["still"]:
        return "still"
    if copy["person_a"] != copy["person_b"]:
        return "found"
    if not comparable:
        return "unclear"
    return "same moment" if copy["same_time"] else "found"


def in_time_order(time: np.ndarray, min_rows: int) -> int:
    """How many rows lie in stretches of ``min_rows`` or more whose stamps never step back.

    The search compares rows as they stand in the file. It misses a copy if the two sides
    were stored in different orders.
    """
    back = np.flatnonzero(time[1:] < time[:-1]) + 1
    size = np.diff([0, *back.tolist(), len(time)])
    return int(size[size >= min_rows].sum())
