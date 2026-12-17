"""Algorithm-owned configuration for the KineticSystems LightGBM baseline."""

from dataclasses import dataclass

from meds_algorithm import AlgorithmConfig


@dataclass(frozen=True)
class KSLightGBMConfig(AlgorithmConfig):
    """Settings the pinned source exposes to a caller; every default is the source's.

    The search space, fixed LightGBM parameters, early stopping (100 of at most 5000 rounds), top-5
    logit ensemble and featurization constants are not duplicated here: they are read from the pinned
    ``missing_xgboost_lightgbm`` modules at run time and recorded in the fitted artifact.

    - ``trials``: Optuna ``RandomSampler`` trials (``experiment.DEFAULT_TRIALS``).
    - ``num_threads``: LightGBM threads per trial (``MXGB_THREADS``). The fitted model depends on it.
    - ``parallel_trials``: trials run at once (``MXGB_PARALLEL_TRIALS``). Execution only: the source plans
      every trial before training, so models do not depend on it.
    - ``featurizer_threads``: Rust featurization/Dataset construction threads
      (``MXGB_FEATURIZER_THREADS``; ``None`` means every core). Execution only.
    - ``window_start``: where each sample's observation window starts. ``"admission"`` (default, the
      paper's single-visit setting): at the latest event at or before the prediction time whose code
      starts with ``admission_code_prefix``, or the subject's first event when there is none.
      ``"full_history"``: always at the subject's first event. The window ends at the prediction time.
      It bounds the events used, and its width sets the ``visit_halves`` split (half the median
      training width: the paper's t_median/2 hours after admission).
    - ``admission_code_prefix``: MEDS code prefix of admission events (MIMIC-IV MEDS:
      ``HOSPITAL_ADMISSION``). Used only with ``window_start="admission"``.
    """

    trials: int = 50
    num_threads: int = 2
    parallel_trials: int = 4
    featurizer_threads: int | None = None
    window_start: str = "admission"
    admission_code_prefix: str = "HOSPITAL_ADMISSION"

    def validate(self):
        super().validate()
        for name in ("trials", "num_threads", "parallel_trials"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be positive")
        if self.featurizer_threads is not None and self.featurizer_threads < 1:
            raise ValueError("featurizer_threads must be positive when set")
        if self.window_start not in ("admission", "full_history"):
            raise ValueError("window_start must be 'admission' or 'full_history'")
        if self.window_start == "admission" and not self.admission_code_prefix:
            raise ValueError(
                "admission_code_prefix must be set when window_start is 'admission'"
            )
