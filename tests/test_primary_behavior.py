"""Required algorithm-owned proof that the implementation performs its primary behavior."""

import json
from pathlib import Path

import polars as pl
from meds_algorithm.conformance.signal import SIGNAL_CODE

from .e2e import TASK, build_fixture, run_e2e


def _auroc(scores: pl.Series, labels: pl.Series) -> float:
    ranks = scores.rank()
    positives = int(labels.sum())
    negatives = len(labels) - positives
    return float(
        (ranks.filter(labels).sum() - positives * (positives + 1) / 2)
        / (positives * negatives)
    )


def _split_features(model_text: str) -> set[str]:
    """Names of the features a LightGBM model file actually splits on."""
    lines = model_text.splitlines()
    names = (
        next(line for line in lines if line.startswith("feature_names="))
        .split("=", 1)[1]
        .split(" ")
    )
    used = set()
    for line in lines:
        if line.startswith("split_feature="):
            used.update(names[int(index)] for index in line.split("=", 1)[1].split())
    return used


def _run(tmp_path: Path, profile: str, *, shuffle_labels: bool):
    dataset, _ = build_fixture(
        tmp_path / "fixture", shuffle_labels=shuffle_labels, n_held_out=200
    )
    labels_dir = dataset / "task_labels" / TASK
    result = run_e2e(
        tmp_path / "run",
        profile=profile,
        external_meds_dir=dataset,
        external_labels_dir=labels_dir,
    )
    predictions = pl.read_parquet(
        result.artifacts["predict_supervised"] / "predictions.parquet"
    ).drop("boolean_value", strict=False)
    held_out = pl.read_parquet(labels_dir / "held_out.parquet")
    joined = predictions.join(
        held_out, on=["subject_id", "prediction_time"], how="inner", validate="1:1"
    )
    assert joined.height == held_out.height
    return result, _auroc(
        joined["predicted_boolean_probability"], joined["boolean_value"]
    )


def test_primary_behavior(profile, tmp_path):
    """The signal code reaches the fitted vocabulary and the ensemble's splits, and drives held-out AUROC."""
    result, auroc = _run(tmp_path / "signal", profile, shuffle_labels=False)
    model_dir = result.artifacts["train_supervised"]
    vocabulary = json.loads((model_dir / "payload.json").read_text())["vocabulary"]
    assert SIGNAL_CODE in vocabulary["occurrence_codes"]
    fitted = json.loads((model_dir / "fitted.json").read_text())
    split_on = set().union(
        *(
            _split_features((model_dir / member["file"]).read_text())
            for member in fitted["members"]
        )
    )
    assert any(name.startswith(f"{SIGNAL_CODE}__") for name in split_on), split_on
    assert auroc > 0.95

    _, shuffled_auroc = _run(tmp_path / "shuffled", profile, shuffle_labels=True)
    assert abs(shuffled_auroc - 0.5) < 0.15
