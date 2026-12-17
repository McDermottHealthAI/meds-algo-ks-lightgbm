# Changes

## 0.1.0

- First release: the KineticSystems LightGBM EHR baseline (ML4H 2026) under the `supervised` profile.
  It runs the pinned source (`707acf1`) and its Rust executor from a managed environment built from the
  source's lockfiles, with a patch that adds static-code presence columns.
- Observation windows start at the latest admission event by default (`window_start`,
  `admission_code_prefix`), following the paper's single-visit setting; `full_history` is available.
- Verified by the shared conformance suite, a signal test with a shuffled-label control, glue tests,
  featurizer parity against the source's NumPy oracle, and a synthetic MEDS-DEV run.
