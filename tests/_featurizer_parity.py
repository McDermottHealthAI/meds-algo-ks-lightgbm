"""Run by the managed source environment's Python: patched Rust featurizer vs the source's own oracle.

Usage: python -I _featurizer_parity.py WORK_DIR

Writes a deterministic randomized stream with numeric, occurrence-only and static codes, featurizes it with
the patched binary (``--dump-config``) for every representation, and checks that

- all non-static columns equal the unpatched source oracle ``reference_features`` (computed without the
  static rows) at the source's own parity tolerance (rtol = atol = 1e-6), names included;
- the appended ``<code>__static__count`` columns are exactly the samples' static presence.
"""

import json
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from missing_xgboost_lightgbm.reference_features import (
    build_reference_event_representations,
)
from missing_xgboost_lightgbm.split_contract import SplitContract, _binary

HOUR_US = 3_600_000_000
work = Path(sys.argv[1])
work.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(20261216)
codes = ("LAB//A", "LAB//B", "DX//C", "DX//D")
occurrence = ("DX//C", "DX//D")
statics = ("GENDER//F", "GENDER//M")
base = datetime(2020, 1, 1)
samples, events = [], []
for sample_id in range(60):
    width_us = int(rng.integers(2, 200)) * HOUR_US // 2
    start = base + timedelta(days=int(rng.integers(0, 50)))
    samples.append(
        (sample_id, start, start + timedelta(microseconds=width_us), width_us / HOUR_US)
    )
    source_row = 0
    for _ in range(int(rng.integers(0, 25))):
        code = codes[int(rng.integers(0, len(codes)))]
        # Integer-hour offsets create exact ties, exercising the source_row tie-break.
        offset = min(int(rng.integers(0, 120)) * HOUR_US, width_us)
        value = None if code in occurrence else float(np.float32(rng.normal(5, 3)))
        events.append(
            (sample_id, start + timedelta(microseconds=offset), code, value, source_row)
        )
        source_row += 1
    if sample_id % 3:
        events.append((sample_id, None, statics[sample_id % 2], None, source_row))

index = pa.table(
    {
        "subject_id": pa.array([s[0] for s in samples], pa.int64()),
        "sample_id": pa.array([s[0] for s in samples], pa.int64()),
        "observation_start": pa.array([s[1] for s in samples], pa.timestamp("us")),
        "prediction_time": pa.array([s[2] for s in samples], pa.timestamp("us")),
        "boolean_value": pa.array([bool(s[0] % 2) for s in samples]),
        "split": pa.array(["train"] * len(samples)),
    }
)
pq.write_table(index, work / "index.parquet")
pq.write_table(
    pa.table(
        {
            "subject_id": pa.array([e[0] for e in events], pa.int64()),
            "time": pa.array([e[1] for e in events], pa.timestamp("us")),
            "code": pa.array([e[2] for e in events], pa.string()),
            "numeric_value": pa.array([e[3] for e in events], pa.float32()),
            "sample_id": pa.array([e[0] for e in events], pa.int64()),
            "source_row": pa.array([e[4] for e in events], pa.int64()),
            "split": pa.array(["train"] * len(events)),
        }
    ),
    work / "events.parquet",
    row_group_size=97,
)

timed = [e for e in events if e[1] is not None]
start_by_sample = {s[0]: s[1] for s in samples}
oracle_events = {
    "sample_id": np.asarray([e[0] for e in timed]),
    "time_hours": np.asarray(
        [(e[1] - start_by_sample[e[0]]) / timedelta(hours=1) for e in timed]
    ),
    "code": np.asarray([e[2] for e in timed]),
    "value": np.asarray([np.nan if e[3] is None else e[3] for e in timed]),
    "source_row": np.asarray([e[4] for e in timed]),
}
widths = np.asarray([s[3] for s in samples])
window = float(widths.max())
halves = 0.5 * float(np.median(widths))
oracle = build_reference_event_representations(
    oracle_events,
    np.arange(len(samples)),
    codes,
    window,
    occurrence_codes=occurrence,
    sample_window_hours=widths,
    halves_split_hours=halves,
)
presence = np.zeros((len(samples), len(statics)), dtype=np.float32)
for sample_id, time, code, *_ in events:
    if time is None:
        presence[sample_id, statics.index(code)] = 1.0

checked = {}
for representation in ("summary", "visit_halves"):
    contract = SplitContract(
        events_path=work / "events.parquet",
        index_path=work / "index.parquet",
        split="train",
        representation=representation,
        codes=codes,
        occurrence_codes=occurrence,
        static_codes=statics,
        observation_window_hours=window,
        halves_split_hours=halves,
        max_component_rows=10_000,
    )
    config = work / f"{representation}.json"
    output = work / f"{representation}.f32"
    config.write_text(
        json.dumps(
            {
                "stream": contract._config(),
                "output_path": str(output),
                "featurizer_threads": 2,
            }
        )
    )
    completed = subprocess.run(
        [str(_binary()), "--dump-config", str(config)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    report = json.loads(completed.stdout)
    values = np.fromfile(output, dtype="<f4").reshape(
        report["rows"], report["feature_count"]
    )
    expected = oracle[representation]
    width = len(expected.names)
    assert tuple(report["feature_names"]) == contract.feature_names
    assert tuple(report["feature_names"][:width]) == expected.names
    assert report["feature_names"][width:] == [
        f"{code}__static__count" for code in statics
    ]
    np.testing.assert_allclose(
        values[:, :width], expected.values, rtol=1e-6, atol=1e-6, equal_nan=True
    )
    np.testing.assert_array_equal(values[:, width:], presence)
    checked[representation] = {
        "rows": report["rows"],
        "features": report["feature_count"],
    }
print(json.dumps(checked))
