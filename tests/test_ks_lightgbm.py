"""Algorithm-specific checks: configuration, MEDS-to-source glue, and the patched source featurizer."""

import json
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path

import polars as pl
import pyarrow.parquet as pq
import pytest

from ks_lightgbm import KSLightGBMConfig
from ks_lightgbm._runtime import _SourceRuntime
from ks_lightgbm._samples import (
    NO_VALUE_SUFFIX,
    _PrefixWriter,
    _Vocabulary,
    assign_samples,
    write_prefixes,
)

T0 = datetime(2021, 3, 1)


@pytest.mark.parametrize(
    "values",
    [
        {"trials": 0},
        {"num_threads": 0},
        {"parallel_trials": 0},
        {"featurizer_threads": 0},
        {"window_start": "visit"},
        {"admission_code_prefix": ""},
    ],
)
def test_config_rejects_nonpositive_settings(values):
    with pytest.raises(ValueError):
        KSLightGBMConfig.from_dict(values)


def test_config_round_trips_in_a_fresh_process(tmp_path):
    config = KSLightGBMConfig(
        trials=7,
        num_threads=3,
        parallel_trials=2,
        featurizer_threads=5,
        window_start="full_history",
        admission_code_prefix="ADMIT",
    )
    path = config.save(tmp_path / "config.json")
    code = (
        "import sys; from ks_lightgbm import KSLightGBMConfig; "
        "print(KSLightGBMConfig.load(sys.argv[1]).to_dict())"
    )
    loaded = subprocess.run(
        [sys.executable, "-c", code, str(path)],
        check=True,
        capture_output=True,
        text=True,
    )
    assert loaded.stdout.strip() == str(config.to_dict())
    assert KSLightGBMConfig.load(path) == config


def _shard(path: Path, rows: list[tuple]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(
        rows,
        schema={
            "subject_id": pl.Int64,
            "time": pl.Datetime("us"),
            "code": pl.String,
            "numeric_value": pl.Float32,
        },
        orient="row",
    ).with_row_index("source_row").with_columns(
        pl.col("source_row").cast(pl.Int64)
    ).write_parquet(path)
    return path


def test_prefixes_windows_and_training_vocabulary(tmp_path):
    hour = timedelta(hours=1)
    shard = _shard(
        tmp_path / "events" / "train" / "0.parquet",
        [
            (1, None, "GENDER//F", None),
            (1, T0, "LAB//A", 1.0),
            (1, T0 + hour, "LAB//A", None),
            (1, T0 + 2 * hour, "DX//B", None),
            (1, T0 + 5 * hour, "LAB//FUTURE", 3.0),
            (2, T0 + 9 * hour, "DX//B", None),
        ],
    )
    keys = pl.DataFrame(
        {
            "subject_id": [1, 2, 3],
            "prediction_time": [T0 + 3 * hour] * 3,
            "split": ["train"] * 3,
        },
        schema={
            "subject_id": pl.Int64,
            "prediction_time": pl.Datetime("us"),
            "split": pl.String,
        },
    )
    samples = assign_samples(keys, [shard])
    writer = _PrefixWriter(tmp_path / "prefixes.parquet")
    windows = write_prefixes([shard], samples, writer)
    writer.close()

    prefix = pl.read_parquet(writer.path)
    assert "LAB//FUTURE" not in prefix["code"].to_list()  # after its prediction time
    assert set(prefix["sample_id"]) == {
        0
    }  # subject 2's only event is after T; subject 3 has none
    starts = dict(zip(windows["subject_id"], windows["observation_start"], strict=True))
    assert starts[1] == T0
    assert starts[2] == starts[3] == T0 + 3 * hour - timedelta(microseconds=1)

    vocabulary = _Vocabulary.fit(writer.path)
    assert vocabulary.numeric_codes == ("LAB//A",)
    assert vocabulary.occurrence_codes == ("DX//B", "LAB//A" + NO_VALUE_SUFFIX)
    assert vocabulary.static_codes == ("GENDER//F",)
    assert (
        _Vocabulary.from_dict(json.loads(json.dumps(vocabulary.to_dict())))
        == vocabulary
    )

    unseen = pl.DataFrame(
        {
            "time": [T0, T0, None, None],
            "code": ["LAB//A", "UNSEEN", "GENDER//F", "GENDER//X"],
            "numeric_value": [None, 1.0, 2.0, None],
        },
        schema={
            "time": pl.Datetime("us"),
            "code": pl.String,
            "numeric_value": pl.Float32,
        },
    )
    applied = vocabulary.apply(unseen)
    assert applied["code"].to_list() == ["LAB//A" + NO_VALUE_SUFFIX, "GENDER//F"]
    assert applied["numeric_value"].null_count() == 2


def test_admission_window_starts_at_the_latest_admission_before_the_prediction_time(
    tmp_path,
):
    hour = timedelta(hours=1)
    shard = _shard(
        tmp_path / "events" / "train" / "0.parquet",
        [
            (1, None, "GENDER//F", None),
            (1, T0, "HOSPITAL_ADMISSION//EW", None),
            (1, T0 + hour, "LAB//OLD", 1.0),
            (1, T0 + 10 * hour, "HOSPITAL_ADMISSION//URGENT", None),
            (1, T0 + 11 * hour, "LAB//NEW", 2.0),
            (1, T0 + 30 * hour, "HOSPITAL_ADMISSION//LATER", None),
            (2, T0 + hour, "LAB//NO_ADMISSION", 3.0),
        ],
    )
    keys = pl.DataFrame(
        {
            "subject_id": [1, 2],
            "prediction_time": [T0 + 12 * hour] * 2,
            "split": ["train"] * 2,
        },
        schema={
            "subject_id": pl.Int64,
            "prediction_time": pl.Datetime("us"),
            "split": pl.String,
        },
    )
    samples = assign_samples(keys, [shard])
    windows = {}
    for prefix_code in ("HOSPITAL_ADMISSION", None):
        writer = _PrefixWriter(tmp_path / f"{prefix_code}.parquet")
        windows[prefix_code] = write_prefixes(
            [shard], samples, writer, admission_prefix=prefix_code
        )
        writer.close()
        windows[prefix_code] = (windows[prefix_code], pl.read_parquet(writer.path))

    samples_by_admission, events = windows["HOSPITAL_ADMISSION"]
    starts = dict(
        zip(
            samples_by_admission["subject_id"],
            samples_by_admission["observation_start"],
            strict=True,
        )
    )
    assert starts == {1: T0 + 10 * hour, 2: T0 + hour}  # no admission: the first event
    subject_one = events.filter(pl.col("subject_id") == 1)["code"].to_list()
    assert subject_one == ["GENDER//F", "HOSPITAL_ADMISSION//URGENT", "LAB//NEW"]

    samples_full, events_full = windows[None]
    assert (
        dict(
            zip(
                samples_full["subject_id"],
                samples_full["observation_start"],
                strict=True,
            )
        )[1]
        == T0
    )
    assert "LAB//OLD" in events_full["code"].to_list()
    assert "HOSPITAL_ADMISSION//LATER" not in events_full["code"].to_list()


def test_prefix_row_groups_never_split_a_sample(tmp_path, monkeypatch):
    monkeypatch.setattr("ks_lightgbm._samples._ROW_GROUP_ROWS", 5)
    frame = pl.DataFrame(
        {
            "subject_id": [1] * 12,
            "time": [T0] * 12,
            "code": ["A"] * 12,
            "numeric_value": [None] * 12,
            "sample_id": [0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 2, 3],
            "source_row": list(range(12)),
            "split": ["train"] * 12,
        }
    )
    writer = _PrefixWriter(tmp_path / "events.parquet")
    writer.write(frame)
    writer.close()
    parquet = pq.ParquetFile(writer.path)
    groups = [
        set(parquet.read_row_group(i)["sample_id"].to_pylist())
        for i in range(parquet.num_row_groups)
    ]
    assert groups == [{0, 1}, {2, 3}]
    assert writer.rows == 12


def test_vocabulary_rejects_codes_that_are_both_static_and_timed(tmp_path):
    path = tmp_path / "prefixes.parquet"
    pl.DataFrame(
        {"time": [None, T0], "code": ["X", "X"], "numeric_value": [None, None]},
        schema={
            "time": pl.Datetime("us"),
            "code": pl.String,
            "numeric_value": pl.Float32,
        },
    ).write_parquet(path)
    with pytest.raises(ValueError, match="both as static and as timed"):
        _Vocabulary.fit(path)


@pytest.mark.skipif(
    sys.platform == "win32", reason="the pinned Rust executor runs on Linux/macOS only"
)
def test_patched_featurizer_matches_the_source_oracle(tmp_path):
    runtime = _SourceRuntime.locate()
    runtime.ensure()
    script = Path(__file__).with_name("_featurizer_parity.py")
    result = subprocess.run(
        [str(runtime.python), "-I", str(script), str(tmp_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    checked = json.loads(result.stdout)
    assert set(checked) == {"summary", "visit_halves"}
