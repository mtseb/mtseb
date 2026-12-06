"""Each loader on a tiny file written in its source's real format."""

import csv
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest

from mtseb._meta import DatasetFile, TaskType
from mtseb.datasets import SegmentationSeries, load
from mtseb.datasets._base import check_files, file_checksum
from mtseb.errors import ChecksumError, DataNotFoundError, MetadataError
from tests.conftest import make_dataset_meta


def segmentation(data: object) -> list[SegmentationSeries]:
    assert isinstance(data, list)
    return [item for item in data if isinstance(item, SegmentationSeries)]


def register(folder: Path, name: str, url: str = "https://example.org/x") -> DatasetFile:
    return DatasetFile(url=url, name=name, checksum=file_checksum(folder / name))


def ts_text(x: np.ndarray, y: list[str], *, is_regression: bool) -> str:
    header = [
        "@problemName Toy",
        "@timeStamps false",
        "@missing false",
        f"@univariate {'true' if x.shape[1] == 1 else 'false'}",
        f"@dimensions {x.shape[1]}",
        "@equalLength true",
        f"@seriesLength {x.shape[2]}",
        "@targetLabel true" if is_regression else f"@classLabel true {' '.join(sorted(set(y)))}",
        "@data",
    ]
    rows = [
        ":".join(",".join(str(value) for value in channel) for channel in series) + f":{label}"
        for series, label in zip(x, y, strict=True)
    ]
    return "\n".join(header + rows) + "\n"


def write_tsml(
    folder: Path, name: str, x: np.ndarray, y: list[str], *, is_regression: bool = False
) -> tuple[DatasetFile, ...]:
    folder.mkdir(parents=True, exist_ok=True)
    files: list[DatasetFile] = []
    for split, rows in (("TRAIN", slice(0, 4)), ("TEST", slice(4, 6))):
        file_name = f"{name}_{split}.ts"
        (folder / file_name).write_text(ts_text(x[rows], y[rows], is_regression=is_regression))
        files.append(register(folder, file_name))
    return tuple(files)


def test_tsml_classification_keeps_shape_labels_and_split(tmp_path: Path) -> None:
    x = np.arange(6 * 2 * 8, dtype=float).reshape(6, 2, 8)
    labels = ["a", "b", "a", "b", "a", "b"]
    files = write_tsml(tmp_path / "tsml", "Toy", x, labels)
    meta = make_dataset_meta(length=8, files=files)
    data = load(meta, tmp_path)
    assert data.x_train.shape == (4, 2, 8)  # pyright: ignore[reportAttributeAccessIssue]
    np.testing.assert_allclose(data.x_test, x[4:])  # pyright: ignore[reportAttributeAccessIssue]
    assert list(data.y_train) == labels[:4]  # pyright: ignore[reportAttributeAccessIssue]


def test_tsml_regression_targets_are_numbers(tmp_path: Path) -> None:
    x = np.random.default_rng(0).standard_normal((6, 1, 8)).round(3)
    targets = ["1.5", "2.0", "3.25", "4", "5", "6.5"]
    files = write_tsml(tmp_path / "tsml", "Toy", x, targets, is_regression=True)
    meta = make_dataset_meta(length=8, types=(TaskType.REGRESSION,), files=files)
    data = load(meta, tmp_path)
    np.testing.assert_allclose(data.y_test.astype(float), [5.0, 6.5])  # pyright: ignore[reportAttributeAccessIssue]


def test_tsml_wrong_length_in_metadata_fails(tmp_path: Path) -> None:
    x = np.zeros((6, 1, 8))
    files = write_tsml(tmp_path / "tsml", "Toy", x, ["a", "b"] * 3)
    meta = make_dataset_meta(length=9, files=files)
    with pytest.raises(MetadataError, match="metadata says 9"):
        load(meta, tmp_path)


def test_tsml_files_must_be_the_two_splits(tmp_path: Path) -> None:
    files = write_tsml(tmp_path / "tsml", "Toy", np.zeros((6, 1, 8)), ["a", "b"] * 3)
    meta = make_dataset_meta(length=8, files=files[:1])
    with pytest.raises(MetadataError, match="files must be exactly"):
        load(meta, tmp_path)


def test_missing_and_corrupt_files_fail_loudly(tmp_path: Path) -> None:
    meta = make_dataset_meta()
    with pytest.raises(DataNotFoundError, match="download"):
        check_files(meta, tmp_path)
    (tmp_path / "tsml").mkdir()
    (tmp_path / "tsml" / "Toy.zip").write_bytes(b"not the file")
    with pytest.raises(ChecksumError, match="md5:0000"):
        check_files(meta, tmp_path)


def test_tsbad_reads_only_evaluation_series_of_its_source(tmp_path: Path) -> None:
    folder = tmp_path / "tsbad"
    folder.mkdir()
    names = [
        "001_SMD_id_1_Facility_tr_100_1st_150.csv",
        "002_SMD_id_2_Facility_tr_80_1st_120.csv",
        "003_NAB_id_1_Web_tr_50_1st_60.csv",
    ]
    with zipfile.ZipFile(folder / "TSB-AD-M.zip", "w") as archive:
        for name in names:
            frame = io.StringIO()
            writer = csv.writer(frame)
            writer.writerow(["c0", "c1", "Label"])
            writer.writerows([[i, -i, int(i >= 150)] for i in range(200)])
            archive.writestr(f"TSB-AD-M/{name}", frame.getvalue())
    (folder / "TSB-AD-M-Eva.csv").write_text("file_name\n" + "\n".join([names[0], names[2]]) + "\n")
    meta = make_dataset_meta(
        name="SMD",
        source="tsbad",
        types=(TaskType.ANOMALY,),
        files=(register(folder, "TSB-AD-M.zip"), register(folder, "TSB-AD-M-Eva.csv")),
        parameters={"tsbad_source": "SMD", "variant": "M"},
    )
    series = load(meta, tmp_path)
    assert isinstance(series, list)
    assert [item.name for item in series] == [names[0]]  # pyright: ignore[reportAttributeAccessIssue]
    first = series[0]
    assert first.values.shape == (2, 200)  # pyright: ignore[reportAttributeAccessIssue]
    assert first.train_end == 100  # pyright: ignore[reportAttributeAccessIssue]
    assert first.labels.sum() == 50  # pyright: ignore[reportAttributeAccessIssue]


def test_tssb_reads_window_and_change_points(tmp_path: Path) -> None:
    folder = tmp_path / "tssb"
    folder.mkdir()
    with zipfile.ZipFile(folder / "tssb.csv.zip", "w") as archive:
        archive.writestr(
            "tssb.csv",
            "dataset,window_size,change_points,time_series\n"
            'Adiac,10,"[3, 6]","[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]"\n',
        )
    meta = make_dataset_meta(name="TSSB", source="tssb", files=(register(folder, "tssb.csv.zip"),))
    (series,) = segmentation(load(meta, tmp_path))
    assert series.window == 10
    assert series.annotations == ((3, 6),)
    assert series.values.shape == (1, 8)


def write_has(folder: Path, rows: list[list[str]]) -> DatasetFile:
    channels = ["x-acc", "y-acc", "z-acc", "x-gyro", "y-gyro", "z-gyro", "x-mag", "y-mag", "z-mag"]
    frame = io.StringIO()
    writer = csv.writer(frame)
    writer.writerow(["ts_id", "change_points", *channels, "lat"])
    writer.writerows(rows)
    folder.mkdir(exist_ok=True)
    with zipfile.ZipFile(folder / "has2023_master.csv.zip", "w") as archive:
        archive.writestr("has2023_master.csv", frame.getvalue())
    return register(folder, "has2023_master.csv.zip")


def test_has_reads_accelerometer_and_magnetometer_only(tmp_path: Path) -> None:
    channels = [json.dumps([float(i)] * 5) for i in range(9)]
    channels[3:6] = ["[]"] * 3  # no gyroscope, as in 144 real recordings
    entry = write_has(tmp_path / "has", [["7", "[2]", *channels, "[]"]])
    meta = make_dataset_meta(name="HAS", source="has", files=(entry,))
    (series,) = segmentation(load(meta, tmp_path))
    assert series.name == "has-7"
    assert series.values.shape == (6, 5)
    np.testing.assert_allclose(series.values[:, 0], [0, 1, 2, 6, 7, 8])
    assert series.annotations == ((2,),)


def test_has_never_evaluates_file_content(tmp_path: Path) -> None:
    entry = write_has(tmp_path / "has", [["8", "__import__('os')", *["[1.0]"] * 9, "[]"]])
    meta = make_dataset_meta(name="HAS", source="has", files=(entry,))
    with pytest.raises(json.JSONDecodeError):
        load(meta, tmp_path)


def test_has_channels_of_different_length_fail(tmp_path: Path) -> None:
    entry = write_has(tmp_path / "has", [["9", "[]", "[1.0, 2.0]", *["[1.0]"] * 8, "[]"]])
    meta = make_dataset_meta(name="HAS", source="has", files=(entry,))
    with pytest.raises(MetadataError, match="lengths"):
        load(meta, tmp_path)


def test_tcpd_reads_every_annotator(tmp_path: Path) -> None:
    folder = tmp_path / "tcpd"
    folder.mkdir()
    (folder / "apple.json").write_text(
        json.dumps(
            {
                "name": "apple",
                "series": [{"raw": [1.0, 2.0, 3.0, 4.0]}, {"raw": [4.0, 3.0, 2.0, 1.0]}],
            }
        )
    )
    (folder / "annotations.json").write_text(
        json.dumps({"apple": {"6": [1], "7": [], "8": [1, 2]}})
    )
    meta = make_dataset_meta(
        name="TCPD",
        source="tcpd",
        files=(register(folder, "apple.json", "make export"), register(folder, "annotations.json")),
    )
    (series,) = segmentation(load(meta, tmp_path))
    assert series.values.shape == (2, 4)
    assert series.annotations == ((1,), (), (1, 2))


def test_tcpd_series_with_missing_values_fail(tmp_path: Path) -> None:
    folder = tmp_path / "tcpd"
    folder.mkdir()
    (folder / "gap.json").write_text(json.dumps({"name": "gap", "series": [{"raw": [1.0, None]}]}))
    (folder / "annotations.json").write_text(json.dumps({"gap": {"1": []}}))
    meta = make_dataset_meta(
        name="TCPD",
        source="tcpd",
        files=(register(folder, "gap.json"), register(folder, "annotations.json")),
    )
    with pytest.raises(MetadataError, match="missing values"):
        load(meta, tmp_path)


def test_monash_skips_series_with_missing_values(tmp_path: Path) -> None:
    folder = tmp_path / "monash"
    folder.mkdir()
    tsf = "\n".join(
        [
            "@relation toy",
            "@attribute series_name string",
            "@attribute start_timestamp date",
            "@frequency daily",
            "@horizon 1",
            "@missing true",
            "@equallength false",
            "@data",
            "T1:2000-01-01 00-00-00:1,2,3,4",
            "T2:2000-01-01 00-00-00:1,?,3",
            "",
        ]
    )
    with zipfile.ZipFile(folder / "toy.zip", "w") as archive:
        archive.writestr("toy.tsf", tsf)
    meta = make_dataset_meta(name="Toy", source="monash", files=(register(folder, "toy.zip"),))
    data = load(meta, tmp_path)
    assert data.names == ("T1",)  # pyright: ignore[reportAttributeAccessIssue]
    np.testing.assert_allclose(data.values[0], [[1, 2, 3, 4]])  # pyright: ignore[reportAttributeAccessIssue]


def test_gifteval_keeps_only_the_test_part(tmp_path: Path) -> None:
    folder = tmp_path / "gifteval"
    folder.mkdir()
    table = pa.table(
        {
            "item_id": ["a", "b"],
            "target": [[float(i) for i in range(100)], [1.0] * 9 + [float("nan")]],
        }
    )
    with (
        pa.OSFile(str(folder / "toy.arrow"), "wb") as sink,
        pa.ipc.new_stream(sink, table.schema) as writer,
    ):
        writer.write_table(table)
    meta = make_dataset_meta(
        name="Toy",
        source="gifteval",
        files=(register(folder, "toy.arrow"),),
        parameters={"test_fraction": 0.1},
    )
    data = load(meta, tmp_path)
    assert data.names == ("a",)  # pyright: ignore[reportAttributeAccessIssue]
    np.testing.assert_allclose(data.values[0], [list(range(90, 100))])  # pyright: ignore[reportAttributeAccessIssue]


def test_gifteval_multivariate_series_keep_their_channels(tmp_path: Path) -> None:
    folder = tmp_path / "gifteval"
    folder.mkdir()
    target = [[float(i) for i in range(20)], [float(-i) for i in range(20)]]
    table = pa.table({"item_id": ["m"], "target": [target]})
    with (
        pa.OSFile(str(folder / "m.arrow"), "wb") as sink,
        pa.ipc.new_stream(sink, table.schema) as writer,
    ):
        writer.write_table(table)
    meta = make_dataset_meta(
        name="M",
        source="gifteval",
        files=(register(folder, "m.arrow"),),
        parameters={"test_fraction": 0.1},
    )
    data = load(meta, tmp_path)
    np.testing.assert_allclose(data.values[0], [[18, 19], [-18, -19]])  # pyright: ignore[reportAttributeAccessIssue]


def test_unknown_source_fails(tmp_path: Path) -> None:
    with pytest.raises(MetadataError, match="unknown source"):
        load(make_dataset_meta(source="nowhere"), tmp_path)
