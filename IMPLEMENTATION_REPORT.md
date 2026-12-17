# Implementation report: KS LightGBM

## Source

- Paper: "A Simple LightGBM Baseline Beats Most Deep Learning Methods for Structured EHR Prediction"
  (ML4H 2026; Steinberg, Ahmed and Wornow, Kinetic Systems), https://openreview.net/pdf?id=aC4vidBsiC.
  OpenReview blocked automated retrieval during implementation; the user then supplied the PDF
  (2026-12-17), and the decisions below were checked against it (section 3.2 and appendix A).
  - The paper's method matches the code at 707acf1: count and summary-statistic columns per code
    (mean, maximum, minimum and others for numeric events), a random hyperparameter search tuned on the
    validation set, and a top-5 ensemble scored on the test set.
  - Single-visit papers: t_median is the median prediction time *in hours past admission* in the
    training set, and the columns are split into the last t_median/2 hours and earlier. This made the
    first version's full-history window a discrepancy, now resolved (decision 1).
  - Multi-visit papers: columns for the current and prior visits. This setting is absent from the code
    at 707acf1 (the `multi_visit_timed` README profile) and is not implemented here.
  - Datasets (appendix A): MIMIC-III Clinical Database v1.4 (11 reproduced papers); MIMIC-IV Clinical
    Database v1.0, v2.0, v2.2, v3.0 and v3.1 (each paper on the release its own pipeline required);
    MIMIC-IV-ED v2.0; MIMIC-IV-Note v2.2 (notes; used only in the note-stacking ablation); and
    MIMIC-CXR / MIMIC-CXR-JPG v2.0.0 (study metadata only, for cohort reconstruction). In total 34
    binary tasks from 20 reproduced papers, each exported to MEDS with the original paper's features,
    labels, splits and patients.
- Repository: https://github.com/KineticSystems/lightgbm-ehr-baseline, subtree `lightgbm_code`.
- Exact revision/version: commit `707acf1b471ec31362e257f959ba6616cc8b08cc`. The package is
  `missing_xgboost_lightgbm` with `PROTOCOL_VERSION = "lightgbm-binary-v10-ensemble"`, its locked
  `uv.lock` (sha256 `9809d78a…21a05`) and the Rust crate `meds-featurizer`, built from
  `Cargo.lock` (sha256 `040deeb3…dbfab`).
- Integration route (ponytail): the source is **not reimplemented**. `ks_lightgbm._runtime` builds a
  managed environment from the exact revision on first use. It runs a shallow fetch of the pinned commit,
  verifies the commit, applies one small patch, runs `uv sync --frozen --no-dev` against the source's own
  lockfile and `cargo build --release --locked`. The result is cached under `$KS_LIGHTGBM_RUNTIME_DIR` or
  `~/.cache/ks_lightgbm/<rev12>-<patch12>` and written to `ready.json`. That file records the source
  revision, the patch, both lockfiles, the trainer binary and `lib_lightgbm.so` digests, plus the platform.
  The fitted payload stores this identity, and prediction refuses a fitted ensemble made by a different
  runtime. Our process never imports the source. `_driver.py` runs in the source environment's
  interpreter (`python -I`) and calls the source's own functions: `experiment.tune_task`,
  `experiment._contract`, `rust_trainer.predict_members`, `modeling.ensemble_probability` and
  `split_contract.restore_prediction_order`.
- Why the source is a separate environment rather than a dependency:
  - It is not on PyPI.
  - Its Rust trainer is found by path *inside its checkout* (`split_contract._binary()` →
    `lightgbm_code/rust_featurizer/target/release/meds-featurizer`), so a wheel install cannot work.
  - It pins its own polars/pyarrow/LightGBM/Optuna/numpy through `uv.lock`, so mixing it into this
    package's environment would change the versions the source was validated with.
- Patch `src/ks_lightgbm/_static_codes.patch` (+93/−4 across 5 files; sha256 `f1449b68…5b9f5`) adds
  **static codes** (MEDS events with a null `time`). See "Scientific assumptions and decisions" below:
  the user chose to patch the binary instead of dropping these events or giving them a pseudo-time.
  The patch only appends columns. With an empty `static_codes` list the binary and Python code behave
  exactly as upstream: the upstream test suites still pass with the patch applied (57 pytest, 13
  `cargo test`). `tests/test_ks_lightgbm.py::test_patched_featurizer_matches_the_source_oracle` checks
  the patched binary's non-static columns against the source's own NumPy oracle
  (`reference_features.build_reference_event_representations`), for both representations, at the
  source's parity tolerance of 1e-6, names included. It also checks that the static columns equal each
  sample's static presence.

## Scientific assumptions and decisions

- Mode: confirmation required (default). Exploratory mode was not enabled.
- Unresolved blocking questions: none for the synthetic implementation. The open items below are
  review items before the demo, not blockers for the local tests.
- Provisional choices still requiring review before a faithful-reproduction claim:
  - Choices 6–9 below are routine defaults adopted without a decision from the user.
  - The paper's multi-visit setting (current and prior visit columns) is not in the source code and is
    not implemented.
  - The admission window (decision 1) uses one code prefix, `HOSPITAL_ADMISSION` by default (MIMIC-IV
    MEDS). The paper's per-paper exports defined each visit from the original paper's cohort; a MEDS
    task whose visit is an ICU stay or ED visit should set `admission_code_prefix` accordingly.

| # | Missing/conflicting detail | Sources consulted | Options and scientific consequences | Choice/rationale and status | User decision or source resolution | Affected code/tests/results |
|---|---|---|---|---|---|---|
| 1 | Where the observation window starts. The source derives tasks with its own windows; MEDS tasks give only `prediction_time`. | `derive_task.py`, `meds_format.py`, `experiment._contract`; paper section 3.2 | (a) The whole patient history up to and including `prediction_time`. (b) A fixed lookback. (c) The current admission. The window width sets the `visit_halves` split, which the paper defines in hours past admission, so (a) moves the split to half the median *history* length (often years). | Configurable `window_start`. The default `"admission"` starts at the latest event at or before `T` whose code starts with `admission_code_prefix` (default `HOSPITAL_ADMISSION`), falling back to the first event; timed events before the start are dropped. `"full_history"` keeps every event up to `T`. The window is `[start, T]` inclusive, as in the source. **Confirmed.** | User first chose "Full history"; after reading the paper (2026-12-17): "Configurable, default admission". | `config.py`, `_samples.write_prefixes`, `test_admission_window_starts_at_the_latest_admission_before_the_prediction_time`, temporal-cutoff conformance tests |
| 2 | Which representations to search | `experiment.tune_task`, `REPRESENTATIONS`; README profiles | `single_visit_timed` searches `summary` and `visit_halves` jointly. `multi_visit_timed` is in the README but not in the code at 707acf1. | Search `summary` + `visit_halves`, the source's `single_visit_timed` profile. The halves split is 0.5 × the median width of the training windows, via the source's `cohort_halves_split_hours`. **Confirmed.** | User: "summary + visit_halves (Recommended)". | `_driver.fit`, fitted.json `representation` |
| 3 | Split mapping and which rows are used | `experiment._validate_partitions`, `tune_task` | The source fits on `train`, early-stops and selects on `validation`, and reports on `test`. | MEDS `train` → `train` (fit); `tuning` → `validation` (early stopping, selection and choice of the top 5 members); predicted splits → `test`. Codes that are only static get a separate **static block**: one presence column per code. **Confirmed.** | User: "Split + static block (Recommended)". | `ks_lightgbm._SOURCE_SPLITS`, `train_supervised` |
| 4 | Static (null-time) MEDS events | `stream.rs` (requires timed events), `meds_format.py` | (a) Drop them, which loses demographics. (b) Give them a pseudo-time, which distorts recency. (c) Patch the binary to emit `<code>__static__count` presence columns. | (c): a minimal patch that only appends columns. **Confirmed.** | User: "Patch the Rust binary". | `_static_codes.patch`, featurizer parity test |
| 5 | Language/runtime | Ponytail rule; `split_contract._binary()` | Pure-Python reimplementation, or a managed external executable. | A managed environment built from the pinned source and lockfiles. **Confirmed.** | User: "Managed Rust executable"; Rust installed in WSL with the user's approval. | `_runtime.py` |
| 6 | Code vocabulary scope | `experiment._contract` (codes from the whole task) | The source builds the vocabulary from every split of its derived task. MEDS conformance forbids fitting on tuning or held-out data. | The vocabulary comes from training prefixes only. This gives the same predictions: a code absent from training has a constant all-missing column, which no tree can split on. **Routine default.** | Required by the contract (split-canary test). | `_samples._Vocabulary`, `fitted_codes` |
| 7 | Numeric vs occurrence codes | `meds_format.MedsTask.occurrence_codes` | The source treats a code as numeric when any value is present. MEDS codes can mix valued and unvalued rows. | A code is numeric if any training row has a value. Its unvalued rows become `<code>//no_numeric_value`, an occurrence code, so they are counted rather than dropped. Non-finite values become null. **Routine default.** | None | `_Vocabulary.apply` |
| 8 | Seeds | `experiment.MODEL_SEED = 0`, `tune_task(tuning_seed=0)` | Fixed at 0, or taken from the request seed. | The request seed sets both. The default seed of 0 reproduces the source. **Routine default.** | None | `_driver.fit` |
| 9 | Size of the observation window | `MedsTask.observation_window_hours` | The source sets one cohort-wide window width; it feeds only validation and window-relative recency features. | The maximum training/validation window width in the run, so every sample's actual window fits. Features use each sample's own `[start, T]`. **Routine default.** | None | `_driver._task` |
| 10 | Decision threshold | `experiment.run` (AUROC/AUPRC only) | The source defines none. | `predicted_boolean_value` is omitted, as the core schema allows. **Resolved from source.** | Source | predictions schema |

## Profile choices

### supervised

- Lifecycle justification: the source is a purely supervised, per-task method. It trains on labeled
  train/validation samples and scores test samples. There is no pretraining, zero-shot or embedding
  stage.
- Implemented profile methods, algorithm-owned configuration and payload formats:
  - `preprocess_data` normalizes the MEDS shards with no labels and nothing fitted
    (`ks_lightgbm/meds-events` v1).
  - `train_supervised` runs the source's 50-trial random search and keeps the top-5 ensemble
    (`ks_lightgbm/source-ensemble` v1).
  - `predict_supervised` scores the requested keys (`ks_lightgbm/predictions` v1).
  - `KSLightGBMConfig` holds only execution settings: `trials` (default 50, the source's
    `TUNING_TRIALS`), `num_threads` (2, `MXGB_THREADS`), `parallel_trials` (4, `MXGB_PARALLEL_TRIALS`)
    and `featurizer_threads` (`MXGB_FEATURIZER_THREADS`). The scientific constants (search space,
    early stopping, top-k, fixed LightGBM parameters) are read from the source and stored in
    `fitted.json` instead of being duplicated here.
- Frozen/fitted parameters and permitted label access:
  - Only `train_supervised` reads labels, from the `train` and `tuning` splits, which must contain both
    classes.
  - It fits the vocabulary on training samples. It fits the halves split on the widths of the training
    windows, which are label-free. The Optuna trials and the ensemble use train and tuning, as in the
    source.
  - `predict_supervised` reads keys only through `PredictionIndex.read()`, and the runner attaches truth.
    The prediction index carries a placeholder label column that the source's task format requires; it
    is never read by featurization or scoring.
- Local and MEDS-DEV evidence for this profile:
  - `uv run pytest -rs`: 20 passed and 3 skipped (two are opt-in markers; one is the optional scaling
    interface).
  - `uv run pytest -m meds_dev -rs`: 1 passed, 19 deselected.
  - `bash scripts/check_distribution.sh` passed.
  - See Verification.

## Source-element ledger

| Source element | Status: ported/adapted/omitted | Implementation evidence | Justification/deviation |
|---|---|---|---|
| Rust stream featurizer (`stream.rs`): aggregates, 10 numeric and 3 occurrence statistics, recency from `T`, `[start, T]` window | ported (run as-is) | `_runtime` builds it; `_driver` calls it through the source | Unchanged except for the static block |
| `visit_halves` representation (full/earlier/recent segments) | ported | source `cohort_halves_split_hours`, `REPRESENTATIONS` | Split = 0.5 × median training window width, as in the source |
| Static presence columns | adapted (patch) | `_static_codes.patch`; parity test | Decision 4; appended columns only |
| Rust LightGBM trainer (`train.rs`, `lightgbm_ffi.rs`), fixed parameters (deterministic, force_col_wise, zero_as_missing + 0.1 offset, max_bin 255, 200k bin sample, 256 MB histogram pool) | ported (run as-is) | `experiment.tune_task` → `rust_trainer` | Parameters recorded in fitted.json `source_constants` |
| Optuna RandomSampler, 50 trials, joint representation/parameter search space, scale_pos_weight up to neg/pos | ported | `experiment.tune_task` | Seed from the request (decision 8); `trials` configurable, default 50 |
| Early stopping (100 rounds, at most 5000) on validation AUROC | ported | source trainer | MEDS `tuning` split serves as validation |
| Best representation by best single trial; uniform logit average of the top 5 trials | ported | `tune_task`, `modeling.ensemble_probability` | Members saved as `model_member_<rank>.txt` |
| Feature-name hash check at prediction | ported | `_driver.predict` compares `feature_name_sha256` | Guards against a featurizer/vocabulary mismatch |
| `split_contract.restore_prediction_order` | ported | `_driver.predict` | Probabilities keyed by `sample_id`, joined 1:1 with the keys |
| `meds_format.MedsTask` task reader | adapted | `_driver._task` builds a task directory from MEDS shards and labels | MEDS-to-source glue in `_samples` |
| `derive_task.py` (cohort/label derivation from raw MEDS) | omitted | none | Labels come from the MEDS task (`external_labels_dir`) |
| `landmark_sampling.py` | omitted | none | Prediction times come from the task |
| `experiment.run` test evaluation, bootstrap CIs, audit inventory | omitted | none | The runner and MEDS-DEV evaluate; the algorithm must not see test labels |
| `fusion.py`, `multimodal_experiment.py` (note/text stacking) | omitted | none | Structured-only baseline; MEDS `text_value` is dropped |
| `python_executor.py` (reference executor) | omitted | none | The Rust executor is the source's production path (`MXGB_EXECUTOR=rust`) |
| `reference_features.py` (NumPy oracle) | used as a test oracle | `tests/_featurizer_parity.py` | Checks parity of the patched featurizer |
| `common_format.py`, `polars_meds.py`, `validate_task.py`, `types.py` | used indirectly | through the source's own calls | Not called directly |
| README `multi_visit_timed` / `visit_scope` profiles | omitted (absent from code) | none | Discrepancy: documented but not implemented at 707acf1 |

## Inputs and predicates

- MEDS assumptions:
  - MEDS 0.4 shards under `data/**/*.parquet` with `subject_id`, `time`, `code` and `numeric_value`;
    `text_value` is ignored.
  - Events with a null time are static.
  - Events at the same timestamp keep their MEDS row order (`source_row`), the source's tie-break.
  - Labels are boolean, keyed by `(subject_id, prediction_time)`.
  - A subject's events are read from the shard that holds the subject, whatever its split directory.
- Required predicate names: none.
- Predicate interpretation and derived features:
  - `external_predicates_file` is accepted and ignored.
  - Features are derived only from raw codes, values and timestamps.
  - Codes that mix valued and unvalued rows are handled as in decision 7.

## Intermediate artifacts

| Command | Payload format/version | Compatibility check | Inputs/provenance |
|---|---|---|---|
| `preprocess_data` | `ks_lightgbm/meds-events` v1: `events/<shard>.parquet` (subject_id, time, code, numeric_value Float32 with non-finite → null, source_row) plus `payload.json` with the row count of each shard | `validate_inputs` checks the format/version before train and predict | MEDS dir only; no labels |
| `train_supervised` | `ks_lightgbm/source-ensemble` v1: `model_member_<rank>.txt` (LightGBM text), `fitted.json` (representation, halves split, feature-name sha256, members, source constants), `trials.json`, `payload.json` (runtime identity, vocabulary, digest of the preprocessing payload) | Prediction re-derives the runtime identity and refuses a mismatch. The source checks the feature-name hash. | Prepared data plus train/tuning labels |
| `predict_supervised` | `ks_lightgbm/predictions` v1: `predictions.parquet` (subject_id, prediction_time, predicted_boolean_probability) | Core schema and key checks | Prepared data, fitted ensemble and key-only index |

Temporary per-sample event prefixes (`_work/`) are removed after each step. Each prefix copies a
sample's history; on full MIMIC-IV this is the dominant disk cost (see Known limitations).

## Scientific deviations

1. The vocabulary is train-only (decision 6). Predictions are the same as with the source's all-split
   vocabulary.
2. Static codes are featurized as presence columns through the patch (decision 4). This extends the
   source, which has no static path.
3. The seed comes from the request (decision 8). Seed 0 reproduces the source's constants.
4. The observation window starts at the latest admission event by default, approximating the paper's
   single-visit cohorts with one MEDS code prefix (decision 1); `window_start="full_history"` is an
   extension.
5. Test-time evaluation, bootstrap CIs, note stacking and task derivation are omitted (see the ledger).
6. The paper's multi-visit setting is not implemented: the source code at 707acf1 does not contain it.

## Verification

### Primary behavior

- Signal and expected behavior: core `build_signal_dataset`, where one code occurs only in the
  histories of positive subjects. The ensemble must use it and rank held-out positives first. With
  shuffled labels it must fall to chance.
- How the signal enters the algorithm's selected codes/features:
  - The signal code must be in the fitted `occurrence_codes`.
  - At least one ensemble member must split on a `<signal code>__…` feature. The test parses
    `split_feature` from each LightGBM model file.
- Example generator used or adaptation made: core `build_signal_dataset` plus `add_split_canaries`,
  with 200 held-out subjects (`tests/e2e.build_fixture`), and the test configuration `trials=6`,
  single-threaded.
- Positive-control result: held-out AUROC 1.000 (the threshold is > 0.95), and the signal feature is
  used by the members.
- Shuffled-label negative-control result: held-out AUROC 0.481 (the requirement is |AUROC − 0.5| < 0.15).

| Suite/run | Exact command | Pass/skip counts | Coverage/result |
|---|---|---|---|
| Local | `uv run pytest -rs` (WSL Ubuntu, Python 3.13) | 20 passed, 3 skipped | Shared conformance suite (label-blind rerun, future perturbation, null world, split canaries, config digest, CLI/SLURM dry runs, report), primary behavior, config validation and round trip, glue windows (admission and full history)/vocabulary, row-group alignment, patched-featurizer parity |
| Distribution | `bash scripts/check_distribution.sh` | passed | sdist → wheel, twine check, installed imports/commands/resources (patch and driver included), orchestration dry run |
| MEDS-DEV | `uv run pytest -m meds_dev -rs` | 1 passed, 19 deselected | `meds-dev-model` runs `algorithms/supervised/model.yaml` (default 50-trial config) on the synthetic fixture; predictions validated |
| MIMIC-IV demo | `uv run pytest -m real_data -rs` | not run | Out of scope for this task: stops before the demo, awaiting the review gate |
| Full target dataset (MIMIC-IV, revision to be fixed at the full-data gate) | not run | not run | Pending: no task bundle was supplied; evaluation is pending |

## Review gates

| Gate | Evidence reviewed | Reviewer/approval | Date or reference |
|---|---|---|---|
| Before MIMIC-IV demo | Source fidelity (paper checked against the code on 2026-12-17: it matches, except the multi-visit setting the code lacks; the window discrepancy found then is resolved by decision 1), routine defaults 6–9, local/MEDS-DEV results above, predicates (none used). Demo plan: `uv run pytest -m real_data -rs` on the MEDS-DEV MIMIC-IV demo and its pinned `mortality/in_icu/first_24h` task, with the default config (50 trials), on Linux with cargo and the runtime prebuilt into `KS_LIGHTGBM_RUNTIME_DIR`. Only aggregate metrics and runner measurements would be reported. | Pending human review; not approved | Requested 2026-12-16 |
| Before full target dataset | Demo result, MIMIC-IV task bundle (not yet supplied), disk for per-sample prefixes, threads/memory per task | Pending; not approved | Not yet requested |

## Resource measurements

| Environment/command | Wall seconds | Peak tree PSS bytes | Peak tree RSS bytes | GPU bytes |
|---|---:|---:|---:|---:|
| WSL2 Ubuntu (12 CPUs, 29 GB), synthetic signal fixture (240 train/tuning samples, 40 held-out), test config, warm runtime, preprocess→train→predict in one process via `/usr/bin/time -v` | 3.9 | not measured | 198,188,000 (largest single process; not a tree total) | 0 |
| Same machine, first-use runtime build (git fetch, `uv sync --frozen`, `cargo build --release --locked`) | ~75 | not measured | not measured | 0 |
| MEDS-DEV integration (`pytest -m meds_dev`, default 50 trials, synthetic) | 30.9 | not measured | not measured | 0 |

The per-step tree PSS/RSS that the runner reports in each artifact's measurements are the reference
numbers for the demo. No clinical-scale measurement exists yet.

## Environment and provenance

- Algorithm commit and dirty state: recorded in the git history of this repository. Report numbers come
  from the working tree that was committed as "Implement the KS LightGBM supervised profile". The
  template is MEDS_algorithm_template `d228849e9d9333f516937fb4a12a4e71b27bc973` (`.copier-answers.yml`).
- Dataset/task identifiers: synthetic fixtures only (`synthetic_signal`/`signal_task`, the core null
  world).
- Dataset, task, and predicate revisions: not applicable (synthetic); no predicates.
- Task-bundle kind (clinical ACES tasks / sampled code-by-horizon tasks) and the commit of the tool that
  built it: none supplied. Evaluation is pending.
- Shared task-bundle identifier/path: none supplied.
- Digest of the bundle's task definitions: none (no bundle).
- Cluster checkout commit and job IDs: none (no cluster run).
- Structured-result branch/PR: none (no evaluation run).
- Dependency/platform/hardware summary:
  - meds-algorithm 0.4.0a10; this package's `uv.lock`; Python 3.13.14 (algorithm environment).
  - Source environment: Python 3.12.13 with the source `uv.lock`; Rust 1.100.1.
  - Linux 6.6 WSL2 x86-64, glibc 2.39, 12 CPUs, 29 GB RAM, no GPU.
  - Runtime identity: binary sha256 `04d48737…e513c`, lib_lightgbm sha256 `573d57e8…1616a`.

## Known limitations

- Linux/macOS only: the source trainer dlopens `lib_lightgbm.so`. Windows raises a clear error.
- The first use needs network access (GitHub, PyPI, crates.io), `git`, `uv` (installed as a dependency)
  and a Rust toolchain. On clusters, prebuild once with `KS_LIGHTGBM_RUNTIME_DIR` on shared storage.
- Each sample's history is copied into a temporary prefix file, so disk use grows as samples ×
  mean history length. Long MIMIC-IV histories with many prediction times per subject may need large
  scratch space.
- `trials` < 50 is for tests only. The default matches the source.
