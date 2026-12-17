"""MEDS-to-source glue: per-sample event prefixes, observation windows and the train-fitted vocabulary.

The pinned source reads one task directory in its own MEDS-derived format: every prediction sample
(``sample_id``) carries a copy of exactly its eligible events, and the index gives each sample an
``observation_start`` and ``prediction_time``. This module writes that format from the prepared shards
and a key table, under the decisions recorded in IMPLEMENTATION_REPORT.md:

- a sample's window is its subject's full timed history up to and including ``prediction_time``:
  ``observation_start`` is the first timed event at or before it, moved to ``prediction_time - 1 Âµs``
  when that is not strictly earlier (the source requires a positive width);
- static events (``time`` null) are kept for the patched executor's static presence columns;
- a code's finite numeric rows feed its numeric statistics; its null-valued rows become the separate
  occurrence code ``<code>//no_numeric_value`` (the source forbids codes mixing both kinds).

The code classification is a population statistic, so ``_Vocabulary.fit`` sees training samples only.
Codes absent from it are dropped from every other split: they would be constant (missing) training
columns, which LightGBM never splits on, so this matches the source's all-split vocabulary.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path

import polars as pl
import pyarrow.parquet as pq

logger = logging.getLogger(__name__)

NO_VALUE_SUFFIX = "//no_numeric_value"
_SAMPLE_CHUNK = 4096
_ROW_GROUP_ROWS = 65_536
_EVENT_SCHEMA = {
    "subject_id": pl.Int64,
    "time": pl.Datetime("us"),
    "code": pl.String,
    "numeric_value": pl.Float32,
    "sample_id": pl.Int64,
    "source_row": pl.Int64,
    "split": pl.String,
}


def prepared_shards(data_dir: Path) -> list[Path]:
    """The prepared event shards in their fixed processing order."""
    shards = sorted((Path(data_dir) / "events").rglob("*.parquet"))
    if not shards:
        raise FileNotFoundError(f"no prepared event shards under {data_dir}")
    return shards


@dataclass(frozen=True)
class _Vocabulary:
    """Training-fitted code classification; ``codes`` orders the source's feature columns."""

    numeric_codes: tuple[str, ...]
    occurrence_codes: tuple[str, ...]
    static_codes: tuple[str, ...]

    @property
    def codes(self) -> tuple[str, ...]:
        return tuple(sorted(self.numeric_codes + self.occurrence_codes))

    @classmethod
    def fit(cls, training_events: Path) -> _Vocabulary:
        stats = (
            pl.scan_parquet(training_events)
            .group_by("code", pl.col("time").is_null().alias("static"))
            .agg(
                pl.col("numeric_value").is_not_null().any().alias("has_value"),
                pl.col("numeric_value").is_null().any().alias("has_null"),
            )
            .collect()
        )
        timed = stats.filter(~pl.col("static"))
        numeric = timed.filter(pl.col("has_value"))
        static = tuple(sorted(stats.filter(pl.col("static"))["code"].to_list()))
        vocabulary = cls(
            numeric_codes=tuple(sorted(numeric["code"].to_list())),
            occurrence_codes=tuple(
                sorted(
                    timed.filter(~pl.col("has_value"))["code"].to_list()
                    + [
                        code + NO_VALUE_SUFFIX
                        for code in numeric.filter(pl.col("has_null"))["code"].to_list()
                    ]
                )
            ),
            static_codes=static,
        )
        overlap = set(vocabulary.static_codes) & set(vocabulary.codes)
        if overlap:
            raise ValueError(
                f"{len(overlap)} codes occur both as static and as timed events in training"
            )
        if not vocabulary.codes:
            raise ValueError(
                "training samples contain no timed events; the source needs at least one code"
            )
        return vocabulary

    def apply(self, frame: pl.DataFrame) -> pl.DataFrame:
        """Rename null-valued rows of numeric codes, drop unfitted codes and clear non-numeric values."""
        static = pl.col("time").is_null()
        renamed = (
            pl.when(
                ~static
                & pl.col("numeric_value").is_null()
                & pl.col("code").is_in(self.numeric_codes)
            )
            .then(pl.col("code") + NO_VALUE_SUFFIX)
            .otherwise(pl.col("code"))
        )
        frame = frame.with_columns(renamed.alias("code")).filter(
            pl.when(static)
            .then(pl.col("code").is_in(self.static_codes))
            .otherwise(pl.col("code").is_in(self.codes))
        )
        numeric = ~static & pl.col("code").is_in(self.numeric_codes)
        return frame.with_columns(
            pl.when(numeric)
            .then(pl.col("numeric_value"))
            .otherwise(None)
            .cast(pl.Float32)
            .alias("numeric_value")
        )

    def to_dict(self) -> dict:
        return {
            "numeric_codes": list(self.numeric_codes),
            "occurrence_codes": list(self.occurrence_codes),
            "static_codes": list(self.static_codes),
            "codes": list(self.codes),
        }

    @classmethod
    def from_dict(cls, values: dict) -> _Vocabulary:
        vocabulary = cls(
            *(
                tuple(values[name])
                for name in ("numeric_codes", "occurrence_codes", "static_codes")
            )
        )
        if list(vocabulary.codes) != values["codes"]:
            raise ValueError("vocabulary codes disagree with their classification")
        return vocabulary


def assign_samples(keys: pl.DataFrame, shards: list[Path]) -> pl.DataFrame:
    """Give each key a ``sample_id``, ordered by split, then shard, subject and prediction time.

    ``keys`` holds ``subject_id``, ``prediction_time`` and the source ``split`` name. Contiguous IDs per
    shard keep the source's row-group pruning effective. Keys are associated by ``sample_id`` only.
    """
    shard_of = pl.concat(
        [
            pl.scan_parquet(shard)
            .select("subject_id")
            .unique()
            .with_columns(pl.lit(rank).alias("shard"))
            for rank, shard in enumerate(shards)
        ]
    ).collect()
    if shard_of["subject_id"].n_unique() != shard_of.height:
        raise ValueError("a subject appears in more than one prepared shard")
    return (
        keys.join(shard_of, on="subject_id", how="left")
        .with_columns(pl.col("shard").fill_null(len(shards)))
        .sort("split", "shard", "subject_id", "prediction_time")
        .with_row_index("sample_id")
        .with_columns(pl.col("sample_id").cast(pl.Int64))
    )


class _PrefixWriter:
    """Append sample-sorted event prefixes to one Parquet file in the source's event schema.

    Each ``write`` receives whole samples. Row groups are cut only at sample boundaries, so no two row
    groups share a ``sample_id``: the source's executor then plans one small component per row group
    instead of merging overlapping groups into one that it rescans in several passes.
    """

    def __init__(self, path: Path):
        self.path = path
        self.rows = 0
        self._writer: pq.ParquetWriter | None = None

    def write(self, frame: pl.DataFrame) -> None:
        frame = frame.select(list(_EVENT_SCHEMA)).cast(_EVENT_SCHEMA)
        if self._writer is None:
            self._writer = pq.ParquetWriter(self.path, frame.to_arrow().schema)
        # Row-group number of each sample: whole samples, about _ROW_GROUP_ROWS rows per group.
        sizes = frame.group_by("sample_id", maintain_order=True).len()
        groups = sizes.with_columns(
            ((pl.col("len").cum_sum() - pl.col("len")) // _ROW_GROUP_ROWS).alias(
                "group"
            )
        )
        frame = frame.join(
            groups.select("sample_id", "group"), on="sample_id", maintain_order="left"
        )
        for (_,), part in frame.group_by("group", maintain_order=True):
            table = part.drop("group").to_arrow()
            self._writer.write_table(table, row_group_size=max(table.num_rows, 1))
            self.rows += table.num_rows
        if frame.is_empty():
            self._writer.write_table(frame.drop("group").to_arrow())

    def close(self) -> None:
        if self._writer is None:
            self.write(pl.DataFrame(schema=_EVENT_SCHEMA))
        self._writer.close()


def write_prefixes(
    shards: list[Path],
    samples: pl.DataFrame,
    writer: _PrefixWriter,
    transform: Callable[[pl.DataFrame], pl.DataFrame] | None = None,
    admission_prefix: str | None = None,
) -> pl.DataFrame:
    """Write every sample's events in its observation window; return samples with their windows."""
    first_event = []
    for rank, shard in enumerate(shards):
        chosen = samples.filter(pl.col("shard") == rank)
        if chosen.is_empty():
            continue
        events = (
            pl.scan_parquet(shard)
            .filter(pl.col("subject_id").is_in(chosen["subject_id"].unique().implode()))
            .collect()
        )
        for chunk in chosen.iter_slices(_SAMPLE_CHUNK):
            prefix = events.join(
                chunk.select("subject_id", "sample_id", "prediction_time", "split"),
                on="subject_id",
            ).filter(
                pl.col("time").is_null() | (pl.col("time") <= pl.col("prediction_time"))
            )
            if admission_prefix is not None:
                admission = (
                    pl.col("code").str.starts_with(admission_prefix)
                    & pl.col("time").is_not_null()
                )
                start = pl.col("time").filter(admission).max().over("sample_id")
                prefix = prefix.filter(
                    pl.col("time").is_null()
                    | start.is_null()
                    | (pl.col("time") >= start)
                )
            first_event.append(
                prefix.filter(pl.col("time").is_not_null())
                .group_by("sample_id")
                .agg(pl.col("time").min().alias("first_event"))
            )
            prefix = prefix.sort("sample_id", "source_row")
            writer.write(transform(prefix) if transform else prefix)
    first = (
        pl.concat(first_event)
        if first_event
        else pl.DataFrame(
            schema={"sample_id": pl.Int64, "first_event": pl.Datetime("us")}
        )
    )
    latest_start = pl.col("prediction_time") - timedelta(microseconds=1)
    return samples.join(first, on="sample_id", how="left").with_columns(
        pl.min_horizontal(
            pl.col("first_event").fill_null(latest_start), latest_start
        ).alias("observation_start")
    )


def write_index(samples: pl.DataFrame, path: Path) -> None:
    """The source's task index; prediction samples carry a constant placeholder label (never read)."""
    if "boolean_value" not in samples.columns:
        samples = samples.with_columns(pl.lit(False).alias("boolean_value"))
    samples.select(
        pl.col("subject_id").cast(pl.Int64),
        pl.col("sample_id").cast(pl.Int64),
        pl.col("observation_start").cast(pl.Datetime("us")),
        pl.col("prediction_time").cast(pl.Datetime("us")),
        pl.col("boolean_value").cast(pl.Boolean),
        pl.col("split").cast(pl.String),
    ).write_parquet(path)
