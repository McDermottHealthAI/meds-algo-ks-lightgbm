"""Source-side driver, executed by the managed environment's Python (never imported by ks_lightgbm).

It calls the pinned ``missing_xgboost_lightgbm`` package exactly as its own ``experiment.run`` does,
split at the boundary the MEDS contract requires: ``fit`` runs ``tune_task`` on the train and validation
samples (the source's whole search, early stopping and top-5 ensemble retention), and ``predict`` scores
another sample set with the retained members through the source's Rust executor and logit ensemble.
The test-split evaluation and audit inventory of ``experiment.run`` are not called: scoring belongs to
MEDS-DEV, and the paper-cohort audits do not exist for MEDS tasks.

Usage: python -I _driver.py {fit,predict} CONFIG.json
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq
from missing_xgboost_lightgbm import experiment, modeling, rust_trainer
from missing_xgboost_lightgbm.common_format import sha256_strings
from missing_xgboost_lightgbm.meds_format import MedsTask
from missing_xgboost_lightgbm.reference_features import cohort_halves_split_hours

TASK_ID = "ks_lightgbm"
# The pinned source's own profile for timed single-window tasks (decision recorded in the report).
TEMPORAL_PROFILE = "single_visit_timed"


def _widths_hours(index):
    start = (
        index["observation_start"].to_numpy().astype("datetime64[us]").astype(np.int64)
    )
    stop = index["prediction_time"].to_numpy().astype("datetime64[us]").astype(np.int64)
    return (stop - start) / 3_600_000_000.0


def _task(task_dir: Path, vocabulary: dict, halves_split_hours: float) -> MedsTask:
    """The source's own task object over a glue-written directory (MedsTask.open needs a test split)."""
    index = pq.read_table(task_dir / "index.parquet")
    manifest = {
        "task": {
            "id": TASK_ID,
            "name": "MEDS task",
            "primary_metric": "AUROC",
            "modalities": ["structured"],
            "note_codes": [],
            # Only a validation bound and matrix-width hint in the source; never a denominator.
            "observation_window_hours": float(np.max(_widths_hours(index))),
            "temporal_profile": TEMPORAL_PROFILE,
            "static_codes": list(vocabulary["static_codes"]),
        },
        "meds": {
            "events": {"file": "events.parquet"},
            "task_index": {"file": "index.parquet"},
        },
    }
    codes = tuple(vocabulary["codes"])
    return MedsTask(
        task_dir,
        manifest,
        tuple(vocabulary["occurrence_codes"]),
        codes,
        halves_split_hours,
        index,
        codes,
    )


def fit(config: dict) -> None:
    task_dir, output_dir = Path(config["task_dir"]), Path(config["output_dir"])
    index = pq.read_table(task_dir / "index.parquet")
    training = pc.equal(index["split"], "train").to_numpy(zero_copy_only=False)
    halves_split_hours = cohort_halves_split_hours(_widths_hours(index)[training])
    source = _task(task_dir, config["vocabulary"], halves_split_hours)
    partitions = {split: source.load(split) for split in ("train", "validation")}
    experiment._validate_partitions(TASK_ID, partitions)
    # The request seed drives both seeds the source fixes to 0 (MODEL_SEED, DEFAULT_TUNING_SEED).
    experiment.MODEL_SEED = int(config["seed"])
    tuned = experiment.tune_task(
        source,
        TASK_ID,
        partitions["train"],
        partitions["validation"],
        output_dir,
        trials=int(config["trials"]),
        tuning_seed=int(config["seed"]),
        threads=int(config["num_threads"]),
        start=time.monotonic(),
        parallel_trials=int(config["parallel_trials"]),
    )
    members = []
    for rank, member in enumerate(tuned.members):
        name = f"model_member_{rank}.txt"
        (output_dir / name).write_text(member.model_string)
        members.append(
            {
                "rank": rank,
                "file": name,
                "trial": member.trial_number,
                "validation_auroc": member.validation_auroc,
                "best_iteration": member.best_iteration,
                "parameters": member.parameters,
            }
        )
    fitted = {
        "protocol_version": experiment.PROTOCOL_VERSION,
        "temporal_profile": TEMPORAL_PROFILE,
        "representation": tuned.representation,
        "searched_representations": list(source.representations),
        "halves_split_hours": halves_split_hours,
        "feature_count": len(tuned.feature_names),
        "feature_name_sha256": sha256_strings(tuned.feature_names),
        "ensemble": {
            "weighting": "uniform_logit_average",
            "validation_auroc": tuned.validation_auroc,
        },
        "members": members,
        "rows": {split: len(data["y"]) for split, data in partitions.items()},
        "source_constants": {
            "trials": int(config["trials"]),
            "ensemble_size": experiment.ENSEMBLE_SIZE,
            "max_boost_rounds": experiment.MAX_BOOST_ROUNDS,
            "early_stopping_rounds": experiment.EARLY_STOPPING_ROUNDS,
            "max_bin": experiment.MAX_BIN,
            "model_seed": experiment.MODEL_SEED,
            "tuning_seed": int(config["seed"]),
            "num_threads": int(config["num_threads"]),
        },
        "construction": tuned.construction,
    }
    (output_dir / "fitted.json").write_text(
        json.dumps(fitted, indent=2, sort_keys=True) + "\n"
    )


def predict(config: dict) -> None:
    task_dir, model_dir = Path(config["task_dir"]), Path(config["model_dir"])
    fitted = json.loads((model_dir / "fitted.json").read_text())
    source = _task(task_dir, config["vocabulary"], fitted["halves_split_hours"])
    contract = experiment._contract(source, "test", fitted["representation"])
    if sha256_strings(contract.feature_names) != fitted["feature_name_sha256"]:
        raise ValueError("prediction features differ from the fitted feature contract")
    print(
        f"predicting {contract.row_count:,} samples with {len(fitted['members'])} members",
        flush=True,
    )
    member_predictions = rust_trainer.predict_members(
        contract=contract,
        model_paths=[model_dir / member["file"] for member in fitted["members"]],
        spill_dir=Path(config["work_dir"]) / "predict_spill",
    )
    probability = contract.restore_prediction_order(
        modeling.ensemble_probability(member_predictions)
    )
    index = pq.read_table(task_dir / "index.parquet", columns=["sample_id", "split"])
    sample_ids = pc.filter(
        index["sample_id"], pc.equal(index["split"], "test")
    ).to_numpy()
    np.savez(
        Path(config["output_path"]),
        sample_id=sample_ids.astype(np.int64),
        probability=probability,
    )


if __name__ == "__main__":
    mode, config_path = sys.argv[1], Path(sys.argv[2])
    {"fit": fit, "predict": predict}[mode](json.loads(config_path.read_text()))
