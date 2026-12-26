# sensor-duplicate-finder

[![tests](https://github.com/recklight/sensor-duplicate-finder/actions/workflows/tests.yml/badge.svg)](https://github.com/recklight/sensor-duplicate-finder/actions/workflows/tests.yml)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

Point it at a folder of sensor recordings (CSV) and it lists every stretch that is in there twice, bit for bit: which rows of which files, and whether both sides come from the same file, the same person or different people. A second of real movement should not repeat to the last bit, so a stretch like that is most likely a mistake in the files, such as a recording saved under two names. The copy can begin at any row.

Author: Fu-Kai Chuang, Independent Researcher, Taiwan

## Install

```bash
pip install git+https://github.com/recklight/sensor-duplicate-finder
```

It needs Python 3.10 or newer and brings NumPy and pandas along.

## Example

In a clone of this repository, make three recordings with two hidden copies, then search:

```bash
python examples/make_example.py example_data
sensor-duplicate-finder example_data --columns ax,ay,az --time t --min-rows 50 \
    --person-from-name "subject([0-9]+)"
```

```text
Recordings: 3, files: 3, people: 3, rows: 9,000
Planted copies: 5 of 5 found inside one recording, 5 of 5 found between two people
Too still, saturated or broken to start a copy: 1,359 of 8,853 places (15.4%). A copy that lies wholly in them is missed.
Copies of 50 rows or more: 2
 rows         relation            file_a  first_a  last_a            file_b  first_b  last_b person_a person_b  same_time  still
  300 different people subject1_walk.csv     2001    2300 subject2_walk.csv      401     700        1        2      False  False
  120        same file subject3_walk.csv      101     220 subject3_walk.csv     2501    2620        3        3      False  False
Written to copies.csv
```

Rows are counted from 1 below the header, and both ends are included. With `same_time` true, the stamps agree too and one moment was stored twice. `still` marks a copy that is mostly a stuck reading.

Before it reports anything, the program copies up to ten pieces with enough movement to other places, in memory only, and looks for them. If one does not come back with the exact rows, it stops without a result. That shows that the search works, not how many real copies it would find.

## Your own files

Give it the columns of one sensor from one kind of device, and one second of rows as `--min-rows`, at least 32. `--person` takes the person from a column instead of the file name; `--sep`, `--no-header` and `--pattern` are for other text files. Everything is held in memory, including every pair of equal blocks, which adds up when one stretch occurs dozens of times.

## Seven public datasets

As a first look, I searched the accelerometer recordings of WISDM, UMAFall, HAPT, MHEALTH, WEDA-FALL, PAMAP2 and HHAR, in 18 searches. None of them found a copy with other time stamps or between two people. The zeros of HHAR are weaker than the others. The search compares rows in file order, and only 13% of the Nexus 4 rows, 76% of the LG watch rows and 90% of the Galaxy Gear rows are in time order for a second or more.

WISDM has two filing mistakes: the files of person 1629 are written twice, and one stretch of person 1649 is filed under two activities. A one-line check for rows with equal stamps and values finds both without this program, and the first was [already published](https://doi.org/10.1038/s41597-026-06860-w).

[results/README.md](results/README.md) has the table, the rule for what counts as a copy, which I tightened after I had seen the first results, and how to repeat it.

## What it does not see

- Copies without movement. In the example that is 15.4% of the places, in the public data up to 29.4%. The program prints the share, and a zero says nothing about those places.
- Copies that were changed: rounded, converted, shifted, resampled.
- Copies broken by lost or added rows, stored in another row order, or shorter than `--min-rows`.

The full list, with what I did not compare or measure, is in [results/README.md](results/README.md#what-the-search-does-not-see).

## Licence

MIT, for the code and the tables in `results/`. No dataset is included. Two of them state their licence in two ways: the HAPT page says CC BY 4.0 while the README in its archive prohibits commercial use, and UMAFall is CC BY 4.0 on figshare but CC BY-NC 4.0 in the university's own repository.

To cite this work, use [CITATION.cff](CITATION.cff).
