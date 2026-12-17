"""The KineticSystems LightGBM EHR baseline (ML4H 2026) under the supervised MEDS profile.

Training and prediction run the pinned source package and its Rust trial executor in a managed
environment (``_runtime``); this module only adapts MEDS inputs to the source's task format
(``_samples``) and keys the ensemble's probabilities back to ``(subject_id, prediction_time)``.
"""

import hashlib
import json
import logging
import shutil
import time
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow.parquet as pq
from meds_algorithm import AlgorithmRepository, PayloadMetadata, SupervisedAlgorithm
from meds_algorithm.requests import (
    PredictSupervisedRequest,
    PreprocessDataRequest,
    TrainSupervisedRequest,
)

from ._runtime import _SourceRuntime
from ._samples import (
    _PrefixWriter,
    _Vocabulary,
    assign_samples,
    prepared_shards,
    write_index,
    write_prefixes,
)
from .config import KSLightGBMConfig

logger = logging.getLogger(__name__)

_DATA_FORMAT = PayloadMetadata(format="ks_lightgbm/meds-events", version=1)
_MODEL_FORMAT = PayloadMetadata(format="ks_lightgbm/source-ensemble", version=1)
_PREDICTIONS_FORMAT = PayloadMetadata(format="ks_lightgbm/predictions", version=1)
#: MEDS split -> the source's split name. Train fits; tuning selects and early-stops.
_SOURCE_SPLITS = {"train": "train", "tuning": "validation"}
_IDENTITY_KEYS = (
    "source_revision",
    "patch_sha256",
    "uv_lock_sha256",
    "Cargo_lock_sha256",
    "binary_sha256",
)


def _digest(path: Path) -> str:
    return "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()


def _read_payload(directory: Path, expected: PayloadMetadata) -> dict:
    path = Path(directory) / "payload.json"
    if not path.is_file():
        raise ValueError(f"missing payload.json in {directory}")
    payload = json.loads(path.read_text())
    if (payload.get("format"), payload.get("version")) != (
        expected.format,
        expected.version,
    ):
        raise ValueError(
            f"expected {expected.format} v{expected.version} in {directory}"
        )
    return payload


class KSLightGBM(SupervisedAlgorithm):
    name = "ks_lightgbm"
    config_type = KSLightGBMConfig

    @property
    def _admission_prefix(self) -> str | None:
        """Code prefix that starts each observation window, or None for the full history."""
        if self.config.window_start == "admission":
            return self.config.admission_code_prefix
        return None

    def validate_inputs(self, request):
        super().validate_inputs(request)
        if isinstance(request, (TrainSupervisedRequest, PredictSupervisedRequest)):
            _read_payload(request.data.directory, _DATA_FORMAT)
        if isinstance(request, PredictSupervisedRequest):
            fitted = _read_payload(request.fitted_algorithm.directory, _MODEL_FORMAT)
            identity = _SourceRuntime.locate().ensure()
            if any(fitted["runtime"][key] != identity[key] for key in _IDENTITY_KEYS):
                raise ValueError(
                    "the fitted ensemble was built by a different source runtime"
                )

    def preprocess_data(self, request: PreprocessDataRequest) -> PayloadMetadata:
        """Label-free normalization of every MEDS shard; nothing is fitted here.

        Keeps ``subject_id``, ``time`` (null for static events), ``code`` and ``numeric_value`` (non-finite
        values become null), drops ``text_value``, and records each event's MEDS row position as
        ``source_row``, the source's tie-break for events sharing a timestamp.
        """
        meds_data = Path(request.meds_dir) / "data"
        shards = sorted(meds_data.rglob("*.parquet"))
        if not shards:
            raise FileNotFoundError(f"no MEDS shards under {meds_data}")
        out = Path(request.output.directory)
        records = []
        started = time.monotonic()
        for number, shard in enumerate(shards, start=1):
            relative = shard.relative_to(meds_data)
            target = out / "events" / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            value = pl.col("numeric_value").cast(pl.Float32)
            (
                pl.scan_parquet(shard)
                .select("subject_id", "time", "code", "numeric_value")
                .with_row_index("source_row")
                .select(
                    pl.col("subject_id").cast(pl.Int64),
                    pl.col("time").cast(pl.Datetime("us")),
                    pl.col("code").cast(pl.String),
                    pl.when(value.is_finite())
                    .then(value)
                    .otherwise(None)
                    .alias("numeric_value"),
                    pl.col("source_row").cast(pl.Int64),
                )
                .sink_parquet(target)
            )
            rows = pl.scan_parquet(target).select(pl.len()).collect().item()
            records.append({"path": relative.as_posix(), "rows": rows})
            logger.info(
                "preprocess: shard %d/%d normalized (%d events)",
                number,
                len(shards),
                rows,
            )
        payload = {**_DATA_FORMAT.to_dict(), "shards": records}
        (out / "payload.json").write_text(json.dumps(payload, indent=2) + "\n")
        logger.info(
            "preprocess: %d shards in %.1fs", len(shards), time.monotonic() - started
        )
        return _DATA_FORMAT

    def train_supervised(self, request: TrainSupervisedRequest) -> PayloadMetadata:
        """Run the source's random search on train (fit) and tuning (selection and early stopping)."""
        out = Path(request.output.directory)
        work = out / "_work"
        work.mkdir()
        shards = prepared_shards(request.data.directory)
        keys = []
        for split, source_split in _SOURCE_SPLITS.items():
            labels = request.labels.read(split)
            if labels["boolean_value"].n_unique() != 2:
                raise ValueError(
                    f"the {split} labels need both classes: the source selects by AUROC"
                )
            logger.info(
                "train: %s has %d samples, %d positive",
                split,
                labels.height,
                labels["boolean_value"].sum(),
            )
            keys.append(
                labels.select(
                    "subject_id", "prediction_time", "boolean_value"
                ).with_columns(pl.lit(source_split).alias("split"))
            )
        samples = assign_samples(pl.concat(keys), shards)
        runtime = _SourceRuntime.locate()
        identity = runtime.ensure()

        started = time.monotonic()
        raw = _PrefixWriter(work / "training_prefixes.parquet")
        training = write_prefixes(
            shards,
            samples.filter(pl.col("split") == "train"),
            raw,
            admission_prefix=self._admission_prefix,
        )
        raw.close()
        vocabulary = _Vocabulary.fit(raw.path)
        logger.info(
            "train: vocabulary fitted on training prefixes: %d numeric, %d occurrence, %d static codes",
            len(vocabulary.numeric_codes),
            len(vocabulary.occurrence_codes),
            len(vocabulary.static_codes),
        )
        task = work / "task"
        task.mkdir()
        events = _PrefixWriter(task / "events.parquet")
        training_prefixes = pq.ParquetFile(raw.path)
        for group in range(
            training_prefixes.num_row_groups
        ):  # row groups hold whole samples
            events.write(
                vocabulary.apply(pl.from_arrow(training_prefixes.read_row_group(group)))
            )
        raw.path.unlink()
        validation = write_prefixes(
            shards,
            samples.filter(pl.col("split") == "validation"),
            events,
            vocabulary.apply,
            admission_prefix=self._admission_prefix,
        )
        events.close()
        write_index(pl.concat([training, validation]), task / "index.parquet")
        logger.info(
            "train: wrote %d prefix events in %.1fs",
            events.rows,
            time.monotonic() - started,
        )

        runtime.run(
            "fit",
            {
                "task_dir": str(task),
                "output_dir": str(out),
                "vocabulary": vocabulary.to_dict(),
                "seed": request.execution.seed,
                "trials": self.config.trials,
                "num_threads": self.config.num_threads,
                "parallel_trials": self.config.parallel_trials,
                "featurizer_threads": self.config.featurizer_threads,
            },
            work,
        )
        shutil.rmtree(work)
        payload = {
            **_MODEL_FORMAT.to_dict(),
            "runtime": identity,
            "prepared_data_payload": _digest(
                Path(request.data.directory) / "payload.json"
            ),
            "vocabulary": vocabulary.to_dict(),
        }
        (out / "payload.json").write_text(json.dumps(payload, indent=2) + "\n")
        return _MODEL_FORMAT

    def predict_supervised(self, request: PredictSupervisedRequest) -> PayloadMetadata:
        """Score every requested key with the retained ensemble; reads keys only, never labels."""
        out = Path(request.output.directory)
        work = out / "_work"
        work.mkdir()
        model_dir = Path(request.fitted_algorithm.directory)
        vocabulary = _Vocabulary.from_dict(
            _read_payload(model_dir, _MODEL_FORMAT)["vocabulary"]
        )
        shards = prepared_shards(request.data.directory)
        keys = request.index.read().select("subject_id", "prediction_time")
        logger.info(
            "predict: %d requested keys over splits %s",
            keys.height,
            list(request.index.splits),
        )
        samples = assign_samples(
            keys.with_columns(pl.lit("test").alias("split")), shards
        )
        events = _PrefixWriter(work / "events.parquet")
        samples = write_prefixes(
            shards,
            samples,
            events,
            vocabulary.apply,
            admission_prefix=self._admission_prefix,
        )
        events.close()
        write_index(samples, work / "index.parquet")
        output = work / "probabilities.npz"
        _SourceRuntime.locate().run(
            "predict",
            {
                "task_dir": str(work),
                "model_dir": str(model_dir),
                "vocabulary": vocabulary.to_dict(),
                "work_dir": str(work),
                "output_path": str(output),
                "featurizer_threads": self.config.featurizer_threads,
            },
            work,
        )
        with np.load(output) as scored:
            probabilities = pl.DataFrame(
                {
                    "sample_id": scored["sample_id"],
                    "predicted_boolean_probability": scored["probability"],
                }
            )
        shutil.rmtree(work)
        predictions = samples.select("sample_id", "subject_id", "prediction_time").join(
            probabilities, on="sample_id", how="left", validate="1:1"
        )
        if predictions["predicted_boolean_probability"].null_count():
            raise RuntimeError("the source executor did not score every requested key")
        predictions.drop("sample_id").write_parquet(out / "predictions.parquet")
        logger.info("predict: wrote %d predictions", predictions.height)
        return _PREDICTIONS_FORMAT


# Declarative implementation/completion metadata, never fitted algorithms or mutable runtime state.
IMPLEMENTATIONS = {
    "supervised": KSLightGBM,
}
PROFILES = tuple(IMPLEMENTATIONS)
STUB_PROFILES: set[str] = set()


def create_repository():
    return AlgorithmRepository(
        IMPLEMENTATIONS, repo=Path(__file__).resolve().parents[2]
    )
