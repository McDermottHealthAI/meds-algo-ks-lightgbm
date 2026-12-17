# KS LightGBM

## Python API and named command

The implementation is `src/ks_lightgbm/ks_lightgbm.py`, with configuration in `config.py`.
Both concrete classes are public package exports:

```python
from ks_lightgbm import KSLightGBM, KSLightGBMConfig

algorithm = KSLightGBM(KSLightGBMConfig())
```

Run typed requests through `meds_algorithm.StepRunner.run(...)` so validation, measurements and
publication apply. Calling an implementation method directly bypasses that execution contract.
After installation, the algorithm's own `ks-lightgbm` command runs the CLI:

```bash
ks-lightgbm commands --profile supervised
```

LightGBM EHR baseline (KineticSystems, ML4H 2026) implemented against the minimal MEDS algorithm contract.

This repository declares the **`supervised`** profiles under version 4 of the minimal MEDS algorithm
contract. The contract standardizes MEDS input, command meanings and arguments, artifact envelopes,
final predictions, measurements, MEDS-DEV packaging, and operational interfaces. The algorithm owns every
computational choice and every intermediate payload.

## What this runs

The KineticSystems LightGBM EHR baseline (ML4H 2026), source revision
`707acf1b471ec31362e257f959ba6616cc8b08cc`. Features are count/recency/value summaries of each
subject's full history up to the prediction time, as `summary` or `visit_halves` representations. A
50-trial random search tunes the representation and LightGBM parameters, with early stopping on the
`tuning` split, and the model is a uniform logit average of the top five trials. See
[IMPLEMENTATION_REPORT.md](IMPLEMENTATION_REPORT.md) for every source element and decision.

The source is not reimplemented. On first use the package fetches the pinned revision, applies a small
patch that adds static-code presence columns (`src/ks_lightgbm/_static_codes.patch`), and builds it from
its own lockfiles (`uv sync --frozen`, `cargo build --release --locked`). Requirements and setup:

- Linux or macOS; the source trainer loads `lib_lightgbm.so`.
- `git`, a Rust toolchain (`cargo`) and network access for the one-time build.
- Set `KS_LIGHTGBM_RUNTIME_DIR` to a shared location to build once per cluster. The default is
  `~/.cache/ks_lightgbm`.
- Fitted ensembles record the runtime identity, and prediction refuses a mismatched runtime.

Each sample's observation window ends at its prediction time. By default (`window_start: admission`)
it starts at the latest event at or before that time whose code starts with `admission_code_prefix`
(`HOSPITAL_ADMISSION`, as in MIMIC-IV MEDS), or at the subject's first event when there is none. This
follows the paper's single-visit setting, where the `visit_halves` split is half the median number of
hours since admission. Set `window_start: full_history` to use every event up to the prediction time.

## License

This package's code is MIT-licensed (see `LICENSE`). The upstream
[lightgbm-ehr-baseline](https://github.com/KineticSystems/lightgbm-ehr-baseline) repository carries no
license. This package does not redistribute it: the source is fetched from GitHub at the pinned commit
when first used, and only a small patch against it ships here. Check the upstream terms before use.

## Algorithm profile commands

- `supervised`: `preprocess_data â†’ train_supervised â†’ predict_supervised`

```bash
ks-lightgbm profiles
ks-lightgbm commands --profile supervised
ks-lightgbm <step> --profile <profile> key=value ...
```

Each profile has `algorithms/<profile>/model.yaml`. Multiple profiles share one Python package and one
registry; select one explicitly for each run. `STUB_PROFILES` tracks implementation status separately.
Read [Software contract](SPEC.md) for exact class responsibilities and step inputs.

Intermediate artifacts may be tensors, files, databases, external-system references, or any other
implementation-owned representation. Generic tests inspect only their `manifest.yaml` envelopes. They
must not assume batches, Lightning, PyTorch, Parquet intermediate data, or iteration order.

## Profile runner (prototype)

Install `uv sync --extra orchestration --extra test`, then fill the input paths and new output directory
in `configs/runs/run.yaml`. Algorithm settings belong under `algorithm`; core validates them using
this repository's concrete Config class.

```bash
uv run ks-lightgbm run --dry-run
uv run ks-lightgbm run execution=local
# Use a NEW output_dir and configure your cluster's resources before submission:
uv run ks-lightgbm run execution=slurm output_dir=/runs/new-cluster-run
```

A dry run prints all resolved arguments, paths, configuration and resources without writing files or
submitting jobs. Local execution uses fresh subprocesses; Submitit submits separate dependent SLURM
jobs. See the [shared runner guide](https://meds-algorithm.readthedocs.io/en/latest/running/#profile-runner-prototype)
for stage subsets, artifact reuse, resource configuration and prototype limitations. The existing
per-step CLI and shell launcher remain available for comparison. This prototype does not implement
Hydra multirun, multi-node training or checkpoint/resume.

## Publishing this algorithm

Follow [the release guide](RELEASING.md) for package metadata, one-time PyPI Trusted Publisher setup,
installed-wheel checks, and version-tag publication. All profiles ship in the `meds-algorithm-ks-lightgbm`
distribution. Tests run in CI; publishing is an explicit workflow dispatch after implementation.

## Inputs and predicates

- `external_meds_dir` is the standard MEDS dataset boundary.
- `external_index_dir` supplies only `(subject_id, prediction_time)` to inference and scoring.
- `external_labels_dir` supplies permitted training targets or explicit in-context examples.
- `external_evaluation_labels_dir`, when supplied, is used only to attach truth after scores are fixed.
- `external_predicates_file` supplies dataset-specific predicates when useful. For MIMIC-IV, reuse the
  predicates from MEDS-DEV. This repository decides whether and how to interpret them.

A command that consumes predicates records their absolute path and SHA-256 digest in its manifest.
Predicates do not imply a standard feature representation.

## Implementing the algorithm

Read [AGENTS.md](AGENTS.md), [SPEC.md](SPEC.md), and
[docs/IMPLEMENTATION_GUIDE.md](docs/IMPLEMENTATION_GUIDE.md) completely before changing implementation
files. The implementation source recorded when this repository was generated is:

```text
https://openreview.net/pdf?id=aC4vidBsiC and https://github.com/KineticSystems/lightgbm-ehr-baseline/tree/707acf1b471ec31362e257f959ba6616cc8b08cc/lightgbm_code
```

The algorithm-owned surface is `src/ks_lightgbm/ks_lightgbm.py` (the typed algorithm), `src/ks_lightgbm/config.py`
(its immutable configuration), `algorithms/<profile>/model.yaml`, and
`tests/e2e.py`. Implement the selected profile methods, define exact intermediate compatibility checks in
`validate_inputs`,
finalize MEDS-DEV command strings, and complete the report. Remove a profile from `STUB_PROFILES` only after it runs end to end. Complete every declared profile.

For each generated test and its purpose, read [the test guide](docs/TESTING.md).

## Configuration and execution ownership

Declare typed fields/defaults in `KSLightGBMConfig`, with `validate()` for constraints. Pass
`config_file=/path/config.yaml` to a step for a JSON/YAML values mapping; unknown fields fail. Core saves
the complete resolved config and original typed request as `config.json` and `request.json` in each
published artifact. These JSON envelopes can be reloaded with the corresponding explicit classes.

Algorithm methods receive typed requests, write payloads into `request.output.directory` (staging), and
return `PayloadMetadata`. `create_repository().run(...)` constructs a fresh algorithm and delegates to
core's runner. It owns measurements, prediction validation, optional post-score truth attachment,
metadata and publication. Never publish from inside algorithm methods or write the reserved metadata files.
Reopen fitted artifacts on each step. Test config/request round trips and execution in a fresh process.

## Verification

```bash
uv run pytest -rs
uv run pytest -m meds_dev -rs
uv run pytest -m real_data -rs
```

- The default suite runs the local end-to-end adapter and contract tests.
- `meds_dev` registers `algorithms/<profile>/model.yaml`, installs this repository from `requirements.txt` in an isolated
  environment, and runs every step of the profile through `meds-dev-model`.
- `real_data` runs the full selected algorithm profile on the MEDS-DEV MIMIC-IV demo, the pinned
  `mortality/in_icu/first_24h` task, and MEDS-DEV's
  MIMIC predicates. Set `MEDS_DEMO_DIR` to reuse an existing demo and `MEDS_DEV_DIR` to reuse a checkout.

Automatic provisioning pins a tested commit of MEDS-DEV `main`, which runs the `profile`/`steps`
descriptors and has the `{predicates_path}` variable. Set `MEDS_DEV_REF` to use another
revision containing those capabilities. A checkout supplied through `MEDS_DEV_DIR` is checked and fails
clearly if it cannot populate them.

Both integration tiers explicitly `algorithm_stub`-skip until implementation is complete. A completed port
must have zero `algorithm_stub` skips and must account for every other skip using `-rs` output.

These commands are gates, not an unordered checklist. Follow the canonical staged workflow in
[docs/IMPLEMENTATION_GUIDE.md](docs/IMPLEMENTATION_GUIDE.md): local, MEDS-DEV, pre-demo report and human
review, MIMIC-IV demo, demo report and human review, authorized full-data run, then final report and GitHub
synchronization. Full-data cluster jobs run only from a clean, pushed commit and use the reviewed shared
task bundle for the selected dataset (for example, MIMIC-IV or NWICU in MEDS format), built upstream from
clinical ACES tasks or randomly sampled code-by-horizon tasks. The provided `real_data` test remains the MIMIC-IV demo regardless of that choice.

Final predictions must conform to MEDS evaluation, contain unique `(subject_id, prediction_time)` keys,
and exactly cover the requested evaluation index. Tests compare the actual key sets; self-reported manifest
counts are not accepted as evidence. Row order is never an association mechanism.

## Measurements

Every command manifest records monotonic wall time and sampled live process-tree memory. On Linux, peak
PSS from `/proc/*/smaps_rollup` is the primary comparison metric; aggregate RSS is retained as a
diagnostic. The measurement method and sampling interval are explicit. GPU measurements and SLURM
`MaxRSS`, when available, are separate metrics. Missing measurements are `null`; observed zero is `0`.
Time and memory are evidence, not portable test thresholds.

## Cluster execution and GitHub communication

```bash
$EDITOR slurm/config.sh
PROFILE=supervised ./slurm/submit.sh --dry-run
PROFILE=supervised ./slurm/submit.sh
scripts/github-sync.sh <run-id>
```

SLURM follows the selected algorithm profile and chains stages by successful dependencies. Structured evidence belongs
under `runs/<run-id>/`; raw logs, datasets, checkpoints, and credentials do not. GitHub synchronization
pushes a `runs/ks_lightgbm/<run-id>` branch and optionally opens a draft PR. A failed push leaves the
result committed and recoverable locally.
