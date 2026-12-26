"""Search the seven public datasets for copies and write the two tables next to this file.

    python results/make_tables.py                    # all 18 searches, about half an hour
    python results/make_tables.py hapt weda_fall     # some of them

It needs the archives listed in datasets.csv, each one unzipped into data/<dataset>/ (or
another folder than data/, given with --data), together with the archives inside it. A search
is only counted if it first finds ten copies that were planted in its recordings, in memory.
"""

from __future__ import annotations

import argparse
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from sensor_duplicate_finder import find_duplicates
from sensor_duplicate_finder.datasets import COMPARISONS, in_time_order, outcome
from sensor_duplicate_finder.recordings import table_rows
from sensor_duplicate_finder.selfcheck import rehearse

HERE = Path(__file__).resolve().parent


def one_search(name: str, data: Path) -> tuple[dict, list[dict]]:
    """The row of public_scan.csv for one search, and its rows of public_copies.csv."""
    setup = COMPARISONS[name]
    n = setup.min_rows
    recs = setup.recordings(data)
    values = [r.values for r in recs]
    planted = rehearse(values, [r.person for r in recs], n)
    if len(planted) != 10 or not all(p.found for p in planted):
        raise SystemExit(f"{name}: not all ten planted copies were found, so no result")

    result = find_duplicates(values, n)
    copies = []
    second_side = [np.zeros(len(v), dtype=bool) for v in values]  # rows stored a second time
    for row, (_, _, b, at, rows) in zip(
        table_rows(recs, result, n), result.copies.tolist(), strict=True
    ):
        copies.append({"search": name, "verdict": outcome(row, setup.stamps)} | row)
        if copies[-1]["verdict"] == "same moment":
            second_side[b][at : at + rows] = True
    count = Counter(c["verdict"] for c in copies)
    ordered = None
    if setup.stamps != "none":
        ordered = sum(in_time_order(r.time, n) for r in recs)
    summary = {
        "search": name,
        "recordings": len(recs),
        "people": len({r.person for r in recs}),
        "rows": sum(map(len, values)),
        "min_rows": n,
        "recordings_long_enough": sum(len(v) >= n for v in values),
        "rows_in_time_order": ordered,
        "starts": result.starts,
        "starts_unusable": result.unusable,
        "planted": len(planted),
        "planted_found": sum(p.found for p in planted),
        "found": count["found"],
        "same_moment": count["same moment"],
        "same_moment_rows": sum(int(rows.sum()) for rows in second_side),
        "unclear": count["unclear"],
        "still": count["still"],
    }
    return summary, copies


def replace_rows(path: Path, name: str, rows: list[dict]) -> None:
    """Put the rows of one search in place of those from an earlier run."""
    if path.exists():
        rows = [r for r in pd.read_csv(path).to_dict("records") if r["search"] != name] + rows
    rows.sort(key=lambda r: list(COMPARISONS).index(r["search"]))  # stable: copies stay in order
    if rows:
        # convert_dtypes keeps whole numbers whole next to an empty field
        pd.DataFrame(rows).convert_dtypes().to_csv(path, index=False, lineterminator="\n")
    elif path.exists():
        path.unlink()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("searches", nargs="*", metavar="search", help=", ".join(COMPARISONS))
    ap.add_argument("--data", type=Path, default=HERE.parent / "data")
    ap.add_argument("--out", type=Path, default=HERE)
    args = ap.parse_args()
    if unknown := set(args.searches) - set(COMPARISONS):
        ap.error(f"no search named {', '.join(sorted(unknown))}")
    args.out.mkdir(parents=True, exist_ok=True)
    for name in args.searches or COMPARISONS:
        began = time.perf_counter()
        summary, copies = one_search(name, args.data)
        replace_rows(args.out / "public_scan.csv", name, [summary])
        replace_rows(args.out / "public_copies.csv", name, copies)
        print(f"{name}: {summary['found']} found, {time.perf_counter() - began:.0f} s", flush=True)


if __name__ == "__main__":
    main()
