# Seven public datasets

A first look, not a full study, at accelerometer recordings of activities and falls, with one search per row of this table (three for the Nexus 4):

| Search | Recordings | People | Shortest copy (rows) | Cannot start a copy | Rows in time order | Copies found |
|---|---:|---:|---:|---:|---:|---:|
| WISDM, phone | 928 | 51 | 32 | 0.1% | 100% | 0 |
| WISDM, watch | 930 | 51 | 32 | <0.1% | 100% | 0 |
| UMAFall, phone | 746 | 19 | 200 | 0 | 100% | 0 |
| UMAFall, SensorTags | 2,751 | 19 | 32 | <0.1% | 100% | 0 |
| HAPT | 61 | 30 | 50 | 18.2% | no stamps | 0 |
| MHEALTH, 3 places | 30 | 10 | 50 | 0 | no stamps | 0 |
| WEDA-FALL | 969 | 25 | 50 | 14.5% | >99.9% | 0 |
| PAMAP2, hand | 14 | 9 | 100 | 10.2% | 100% | 0 |
| PAMAP2, chest | 14 | 9 | 100 | 4.7% | 100% | 0 |
| PAMAP2, ankle | 14 | 9 | 100 | 14.9% | 100% | 0 |
| HHAR, Galaxy S3 | 17 | 9 | 100 | 3.7% | 99.9% | 0 |
| HHAR, Galaxy S3 mini | 18 | 9 | 100 | 0 | 98.4% | 0 |
| HHAR, Galaxy S+ | 18 | 9 | 50 | 29.4% | 100% | 0 |
| HHAR, Nexus 4 | 18 | 9 | 200 | 0 | 13.4% | 0 |
| HHAR, Galaxy Gear | 16 | 8 | 100 | 0 | 89.9% | 0 |
| HHAR, LG watch | 18 | 9 | 200 | 0 | 76.1% | 0 |

- Shortest copy: about one second at the sampling rate of the release, and at least 32 rows. For HHAR I took the rate from the median step between the time stamps of each model.
- Cannot start a copy: the share of places that are too still, saturated or broken by a lost row. A copy that lies wholly in them is missed.
- Rows in time order: the share of rows in stretches of the shortest length whose time stamps never step back. The search compares rows as they stand in the file, so a copy is missed if its two sides were stored in different orders. HAPT and MHEALTH carry no stamps, so there I cannot tell.

## What counts as a copy

A zero means that the search found no two recordings in that row of the table, and no two parts of one recording, with a common stretch of that length or longer that is equal in every bit of all three axes, runs in file order, and has other time stamps or belongs to another person. It says nothing about the places that cannot start a copy. I tightened this rule to other stamps or another person after I had seen the results for WISDM, UMAFall and HAPT. Under the first rule, any stretch stored twice, WISDM would count.

[public_scan.csv](public_scan.csv) counts two more kinds apart, and both are 0 in all 18 searches: `still`, a copy that is mostly a stuck reading, and `unclear`, a copy within one person where the stamps cannot tell whether one moment was stored twice, because there are none or because each file starts again at zero.

180 of 180 planted copies were found. Only pieces with enough movement to start a copy were planted, so this is not a detection rate. It shows that the search works, not that the files are read correctly; the readers have been tested on real copies only with WISDM.

## Notes on the datasets

- WISDM has two filing mistakes. The files of person 1629 are written twice, 69,673 rows on the phone and 64,904 rows on the watch, which the [SIDDHA data paper](https://doi.org/10.1038/s41597-026-06860-w) has already reported. And 1,160 rows of person 1649's watch are filed under both kicking and catching. The time stamps repeat as well, so one line of pandas on each file finds both without this program: `df.duplicated(["t", "x", "y", "z"])`.
- HHAR stores many rows out of order, so three of its zeros say less than the others: only 13% of the Nexus 4 rows, 76% of the LG watch rows and 90% of the Galaxy Gear rows are in a stretch of the shortest length that is in time order. In the Nexus 4 recordings it is mostly two neighbouring rows that are swapped, every few dozen rows. In nine of the LG watch recordings most rows are out of place, in small groups that run backwards. Three of the 18 LG watch recordings hold a single row, so only 15 were compared.
- For UMAFall I used the corrected version. The older archive on the same page has unreadable numbers for person 13.
- WEDA-FALL comes at several rates. I used the 50 Hz files, the rate the watch recorded at.

## What the search does not see

- **Copies without movement.** A block of the shortest length can only start a copy if its magnitude varies by three sensor steps (standard deviation), each axis takes three values or more, no axis spends over half of it at the recording's minimum or maximum, and no row is lost. The block has to pass in both recordings, each with its own minimum and maximum. A copy without one such block is missed. Slow turning is too, when the axes change and the magnitude does not.
- **Altered copies**: rounded, in other units, shifted, resampled, with a sign flipped or axes swapped. I also tried a search for values moved by less than half a step. It passed its own check on one of the five searches I tried it on (HAPT), so it is not in here and I claim nothing about such copies.
- **Broken copies**, where rows were lost, added or mixed in before the shortest length is reached. I cut WISDM at each change of activity, so a copy across a cut needs 32 rows on one side of it.
- **Repeats close together.** Within one recording, two sides that start less than the shortest length apart are not reported.
- **Short copies.** The limit is a number of rows, not a time: 32 rows are 1.6 s at 20 Hz, but 0.64 s on the WISDM devices that ran at 50 Hz.
- **Copies stored in another row order**, which matters most in HHAR, as described above.
- **What I did not compare**: different datasets, HHAR models, the phone and the watch of WISDM, the phone and the SensorTags of UMAFall, the three places of PAMAP2. No gyroscopes, and only the 16 g accelerometer of PAMAP2, not the 6 g one.

I did not measure how much copies inflate the accuracy of a classifier.

## Files, and how to repeat it

- [public_scan.csv](public_scan.csv): the counts of the 18 searches. Each Nexus 4 recording is in two of its three searches.
- [public_copies.csv](public_copies.csv): every copy, here only the two filing mistakes in WISDM.
- [datasets.csv](datasets.csv): the page, the archive with its size and SHA-256, and the licence of each dataset.

Install the package, download the archives in datasets.csv and unzip each one into a folder of its own, `data/<dataset>/`, named as in the first column: `data/wisdm/`, `data/weda-fall/` and so on. The archives of WISDM, PAMAP2 and HHAR hold more archives, which have to be unzipped there too; for HHAR only `Activity recognition exp.zip` is needed. Then run [make_tables.py](make_tables.py):

```bash
python results/make_tables.py --data data
```

On my machine all 18 searches took 24 minutes on one core and at most 831 MB of memory.
