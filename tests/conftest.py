"""Connect this algorithm to the shared acceptance suite."""

from pathlib import Path

import pytest
from meds_algorithm.conformance.cases import AlgorithmCase

from ks_lightgbm.config import KSLightGBMConfig
from ks_lightgbm.ks_lightgbm import STUB_PROFILES, create_repository

from .e2e import fitted_codes, prepare_meds_dev_run, run_e2e


@pytest.fixture(scope="session")
def algorithm_case():
    return AlgorithmCase(
        root=Path(__file__).resolve().parents[1],
        name="ks_lightgbm",
        create_repository=create_repository,
        configurations=(
            KSLightGBMConfig(),
            KSLightGBMConfig(
                trials=6, num_threads=1, parallel_trials=1, featurizer_threads=1
            ),
            KSLightGBMConfig(window_start="full_history"),
        ),
        stub_profiles=STUB_PROFILES,
        run_e2e=run_e2e,
        fitted_codes=fitted_codes,
        prepare_meds_dev_run=prepare_meds_dev_run,
    )


@pytest.fixture(scope="session", params=create_repository().profiles)
def profile(request):
    return request.param
