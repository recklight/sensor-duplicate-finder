"""The dataset readers, on a few made-up lines in the layout of each release."""

import numpy as np
import pytest

from sensor_duplicate_finder.datasets import (
    COMPARISONS,
    in_time_order,
    outcome,
    read_hapt,
    read_hhar,
    read_mhealth,
    read_pamap2,
    read_umafall,
    read_weda_fall,
    read_wisdm,
)


def put_file(root, name, *lines):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(f"{line}\n" for line in lines))
    return path


def summary(recordings):
    return [(r.person, r.label, r.first_row, r.values.tolist()) for r in recordings]


def stamps(recordings):
    return [None if r.time is None else r.time.tolist() for r in recordings]


def test_wisdm_starts_a_recording_at_each_change_of_activity(tmp_path):
    name = "wisdm-dataset/raw/watch/accel/data_1640_accel_watch.txt"
    put_file(
        tmp_path,
        name,
        "1640,M,7,-0.36476135,8.793503,1.0550842;",
        "1640,M,9,0,0,1;",
        "1640,O,11,0,2,0;",
        "1640,M,13,3,0,0;",
    )
    got = list(read_wisdm(tmp_path, "watch"))
    assert summary(got) == [
        (1640, "M", 0, [[-0.36476135, 8.793503, 1.0550842], [0, 0, 1]]),
        (1640, "O", 2, [[0, 2, 0]]),
        (1640, "M", 3, [[3, 0, 0]]),
    ]
    assert stamps(got) == [[7, 9], [11], [13]]
    with pytest.raises(ValueError, match=r"datasets\.csv"):
        list(read_wisdm(tmp_path, "phone"))
    put_file(tmp_path, name, "1641,M,7,0,0,1;")
    with pytest.raises(ValueError, match="another person"):
        list(read_wisdm(tmp_path, "watch"))


def umafall_trial(root, number, *rows):
    """A file with the header of the release, which pads its lines with spaces."""
    header = [
        "% ID: Subject_07_ADL_Hopping",
        "",
        "%hidden; 0; RIGHTPOCKET; some phone",
        "%hidden; 1; WAIST; SensorTag",
        "%hidden; 2; ANKLE; SensorTag",
        "% TimeStamp; Sample No; X-Axis; Y-Axis; Z-Axis; Sensor Type; Sensor ID;",
    ]
    name = f"UMAFall_Subject_07_ADL_Hopping_{number}_2017-01-02_10-20-30.csv"
    put_file(root, name, *(line.ljust(90) for line in header), *rows)


def test_umafall_splits_the_nodes_and_leaves_out_other_sensors(tmp_path):
    # ms, sample number, x, y, z, kind (0 accelerometer, 1 gyroscope, 2 magnetometer), node
    umafall_trial(
        tmp_path, 12, "1;1;0.5;0;0;0;0", "2;1;0;8;0;1;0", "3;1;0;1;0;0;2", "4;1;6;0;0;2;1"
    )
    umafall_trial(tmp_path, 3, "1;1;0.25;0;0;0;0", "5;1;0;2;0;0;2", "6;2;0;3;0;0;2")
    # node 1 sent no accelerometer rows, and trial 3 comes before trial 12
    got = list(read_umafall(tmp_path, "SensorTag"))
    assert summary(got) == [
        (7, "ADL_Hopping ANKLE", 0, [[0, 2, 0], [0, 3, 0]]),
        (7, "ADL_Hopping ANKLE", 0, [[0, 1, 0]]),
    ]
    assert stamps(got) == [[5, 6], [3]]
    phone = [r.values.tolist() for r in read_umafall(tmp_path, "phone")]
    assert phone == [[[0.25, 0, 0]], [[0.5, 0, 0]]]


@pytest.mark.parametrize(
    ("row", "message"), [("2;1;0.5", None), ("2;1;0;0;0;0;5", "does not list node")]
)
def test_umafall_stops_at_a_short_line_or_an_unknown_node(tmp_path, row, message):
    umafall_trial(tmp_path, 1, "1;1;0;0;0;0;0", row)
    with pytest.raises(ValueError, match=message):
        list(read_umafall(tmp_path, "phone"))


def test_hapt_goes_by_person_and_then_by_experiment(tmp_path):
    for name in ("acc_exp05_user01", "acc_exp02_user03", "acc_exp04_user01", "gyro_exp04_user01"):
        put_file(tmp_path, f"RawData/{name}.txt", f"{int(name.split('exp')[1][:2])} 0 1")
    got = list(read_hapt(tmp_path))
    assert summary(got) == [
        (1, "", 0, [[4, 0, 1]]),
        (1, "", 0, [[5, 0, 1]]),
        (3, "", 0, [[2, 0, 1]]),
    ]
    assert stamps(got) == [None] * 3


def test_mhealth_takes_the_three_accelerometers_out_of_24_columns(tmp_path):
    for person in (2, 10):
        put_file(
            tmp_path, f"mHealth_subject{person}.log", "\t".join(str(person + c) for c in range(24))
        )
    assert summary(read_mhealth(tmp_path)) == [
        (person, place, 0, [[person + c, person + c + 1, person + c + 2]])
        for person in (2, 10)
        for place, c in (("chest", 0), ("left ankle", 5), ("right lower arm", 14))
    ]


def test_weda_fall_uses_only_the_recorded_rate_and_the_raw_axes(tmp_path):
    names = "accel_time_list,accel_x_list,accel_y_list,accel_z_list"
    for name, x in (
        ("50Hz/F05/U21_R02_accel.csv", 1),
        ("50Hz/F05/U03_R01_accel.csv", 2),
        ("50Hz/F05/U03_R01_vertical_accel.csv", 3),
        ("25Hz/F05/U03_R01_accel.csv", 4),
    ):
        put_file(tmp_path, f"dataset/{name}", names, f"0.0,{x},0,9.8", f"0.019,{x},0,9.7")
    got = list(read_weda_fall(tmp_path))
    assert summary(got) == [
        (3, "F05", 0, [[2, 0, 9.8], [2, 0, 9.7]]),
        (21, "F05", 0, [[1, 0, 9.8], [1, 0, 9.7]]),
    ]
    assert [r.file for r in got] == ["F05/U03_R01_accel.csv", "F05/U21_R02_accel.csv"]
    assert stamps(got) == [[0, 19]] * 2


@pytest.mark.parametrize(("place", "column"), [("hand", 4), ("chest", 21), ("ankle", 38)])
def test_pamap2_keeps_the_rows_lost_on_the_radio_link(tmp_path, place, column):
    whole = " ".join(f"{c}.5" for c in range(54))
    lost = "0.51 1 100" + " NaN" * 51
    for part in ("Optional", "Protocol"):
        put_file(tmp_path, f"{part}/subject105.dat", whole, lost)
    reader, options = COMPARISONS[f"pamap2_{place}"].reader, COMPARISONS[f"pamap2_{place}"].options
    assert reader is read_pamap2
    got = list(reader(tmp_path, *options))
    assert [(r.person, r.file) for r in got] == [
        (105, "Protocol/subject105.dat"),
        (105, "Optional/subject105.dat"),
    ]
    for r in got:
        np.testing.assert_array_equal(
            r.values, [[column + 0.5, column + 1.5, column + 2.5], [np.nan] * 3]
        )
    assert stamps(got) == [[500, 510]] * 2


def test_hhar_starts_a_recording_at_each_change_of_person_or_unit(tmp_path):
    rows = [  # x, person, model, unit
        (1, "b", "gear", 2),
        (2, "b", "gear", 2),
        (3, "b", "lgwatch", 2),
        (4, "b", "gear", 1),
        (5, "c", "gear", 1),
    ]
    put_file(
        tmp_path,
        "Watch_accelerometer.csv",
        "Index,Arrival_Time,Creation_Time,x,y,z,User,Model,Device,gt",
        *(
            f"0,0,{10 * x},{x},0,0,{who},{model},{model}_{unit},walk"
            for x, who, model, unit in rows
        ),
    )
    got = list(read_hhar(tmp_path, "Watch", "gear"))
    assert summary(got) == [
        ("b", "gear_2", 0, [[1, 0, 0], [2, 0, 0]]),
        ("b", "gear_1", 3, [[4, 0, 0]]),
        ("c", "gear_1", 4, [[5, 0, 0]]),
    ]
    assert stamps(got) == [[10, 20], [40], [50]]
    assert [r.person for r in read_hhar(tmp_path, "Watch", "gear", "c")] == ["c"]


def test_every_two_nexus_4_users_meet_in_a_search():
    groups = [setup.options[2] for name, setup in COMPARISONS.items() if "nexus4" in name]
    met = {frozenset((a, b)) for people in groups for a in people for b in people}
    assert len(met) == 9 * 8 / 2 + 9


@pytest.mark.parametrize(
    ("stamp_kind", "changed", "expected"),
    [
        ("real", {}, "same moment"),
        ("real", {"same_time": False}, "found"),
        ("real", {"person_b": 2}, "found"),
        ("real", {"person_b": 2, "still": True}, "still"),
        ("from zero", {}, "same moment"),
        ("from zero", {"file_b": "b"}, "unclear"),
        ("from zero", {"file_b": "b", "person_b": 2}, "found"),
        ("none", {}, "unclear"),
        ("none", {"person_b": 2}, "found"),
    ],
)
def test_what_a_copy_counts_as(stamp_kind, changed, expected):
    copy = dict(person_a=1, person_b=1, file_a="a", file_b="a", same_time=True, still=False)
    assert outcome(copy | changed, stamp_kind) == expected


def test_rows_in_time_order():
    time = np.array([1, 2, 2, 5, 4, 6, 3, 7, 8, 9])  # stretches of 4, 2 and 4 rows
    assert [in_time_order(time, n) for n in (2, 3, 4, 5)] == [10, 8, 8, 0]
    assert [in_time_order(time[::-1], n) for n in (2, 3)] == [6, 0]
