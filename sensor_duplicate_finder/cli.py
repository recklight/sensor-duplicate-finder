"""The sensor-duplicate-finder command."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from .matching import find_duplicates
from .recordings import read_folder, table_rows
from .selfcheck import Planted, rehearse

EACH = 5  # copies planted of each kind
SHOWN = 50  # copies printed; the CSV holds all of them
COLUMNS = [
    "rows",
    "relation",
    "file_a",
    "first_a",
    "last_a",
    "file_b",
    "first_b",
    "last_b",
    "person_a",
    "person_b",
    "same_time",
    "still",
]


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="sensor-duplicate-finder",
        description="Find stretches of sensor recordings that were written twice, bit for bit.",
    )
    ap.add_argument("folder", type=Path, help="folder with the recordings, searched recursively")
    ap.add_argument(
        "--columns", required=True, help="value columns of one sensor, for example ax,ay,az"
    )
    ap.add_argument(
        "--min-rows",
        type=int,
        required=True,
        help="shortest copy to report; one second of rows, and 32 or more, is a good start",
    )
    ap.add_argument("--time", help="time column, to tell whether both sides have the same stamps")
    who = ap.add_mutually_exclusive_group()
    who.add_argument("--person", help="column that names the person")
    who.add_argument(
        "--person-from-name",
        metavar="REGEX",
        help="take the person from the file name instead, for example 'subject([0-9]+)'",
    )
    ap.add_argument("--pattern", default="*.csv", help="which files to read (default: *.csv)")
    ap.add_argument(
        "--sep", default=",", help="field separator: a character, tab or space (default: a comma)"
    )
    ap.add_argument(
        "--no-header",
        action="store_true",
        help="the files have no header; give columns as numbers, the first one is 1",
    )
    ap.add_argument(
        "--out", type=Path, default=Path("copies.csv"), help="result table (default: copies.csv)"
    )
    return ap


def planted_line(plants: list[Planted], each: int, between: str) -> str:
    parts = []
    for kind, where in (("within", "inside one recording"), ("between", f"between two {between}")):
        found = [p.found for p in plants if p.kind == kind]
        text = f"{sum(found)} of {len(found)} found {where}"
        if len(found) < each:
            text += f" ({each - len(found)} more did not fit)"
        parts.append(text)
    return "Planted copies: " + ", ".join(parts)


def search_folder(args: argparse.Namespace) -> None:
    n = args.min_rows
    if n < 8:
        raise ValueError("--min-rows has to be 8 or more, shorter pieces repeat by chance")
    if args.out.exists():
        raise ValueError(f"{args.out} exists already, name another file with --out")
    if not args.out.parent.is_dir():
        raise ValueError(f"there is no folder {args.out.parent} to write {args.out.name} to")

    def column(name: str | None) -> str | int | None:
        return int(name) - 1 if name and args.no_header else name

    recs = read_folder(
        args.folder,
        [column(c.strip()) for c in args.columns.split(",")],
        time=column(args.time),
        person=column(args.person),
        person_from_name=args.person_from_name,
        pattern=args.pattern,
        sep={"tab": "\t", "space": r"\s+"}.get(args.sep, args.sep),
        header=not args.no_header,
    )
    if not recs:
        raise ValueError(f"no rows in files named {args.pattern} below {args.folder}")
    values = [r.values for r in recs]
    people = {r.person for r in recs if r.person is not None}
    print(
        f"Recordings: {len(recs)}, files: {len({r.file for r in recs})}, "
        + (f"people: {len(people)}, " if people else "")
        + f"rows: {sum(map(len, values)):,}"
    )
    short = sum(len(v) < n for v in values)
    if short:
        print(f"Recordings shorter than {n} rows, not searched: {short}")

    owners = [r.file if r.person is None else r.person for r in recs]
    plants = rehearse(values, owners, n, each=EACH)
    print(planted_line(plants, EACH, "people" if people else "files"))
    if not plants:
        raise ValueError(
            "no copy could be planted, so finding none would say nothing: the recordings are "
            f"too still, or shorter than {3 * n} rows"
        )
    if not all(p.found for p in plants):
        raise ValueError(
            "the search missed copies planted in these recordings, so I report nothing. "
            "Recordings from different kinds of sensor belong in separate searches"
        )

    result = find_duplicates(values, n)
    print(
        f"Too still, saturated or broken to start a copy: {result.unusable:,} of "
        f"{result.starts:,} places ({result.unusable / result.starts:.1%}). "
        "A copy that lies wholly in them is missed."
    )
    table = pd.DataFrame(table_rows(recs, result, n), columns=COLUMNS)
    if not people:
        table = table.drop(columns=["person_a", "person_b"])
    if args.time is None:
        table = table.drop(columns="same_time")
    table.to_csv(args.out, index=False)
    if table.empty:
        print(f"Copies of {n} rows or more in the rest: none")
    else:
        print(f"Copies of {n} rows or more: {len(table)}")
        print(table.head(SHOWN).to_string(index=False))
        if len(table) > SHOWN:
            print(f"... and {len(table) - SHOWN} more")
    print(f"Written to {args.out}")


def main(argv: Sequence[str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        search_folder(args)
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0
