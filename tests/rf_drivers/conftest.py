"""Pytest configuration for the ``analysis.rf_drivers`` tests.

Two things happen here:

* the suite refuses to run when ``analysis`` resolves to another checkout (the
  conda environment's editable install points at the main working tree unless
  ``PYTHONPATH`` names this worktree's ``src``);
* tests marked ``rf_drivers_real_data`` are skipped unless the environment
  variable ``RF_DRIVERS_CONFIG`` names a config file whose data root exists.
  They read the experimental data and never write to it.
"""

import os
from pathlib import Path

import pytest

from analysis.rf_drivers.interpreter_guard import require_own_checkout

REAL_DATA_ENV_VAR = "RF_DRIVERS_CONFIG"

# Nothing here draws, but a test imports the pipeline's heatmap code, which imports pyplot.
os.environ.setdefault("MPLBACKEND", "Agg")

require_own_checkout()


def pytest_collection_modifyitems(config, items):
    if os.environ.get(REAL_DATA_ENV_VAR):
        return
    skip = pytest.mark.skip(
        reason=f"real-data test: set {REAL_DATA_ENV_VAR} to a config file to run it"
    )
    for item in items:
        if "rf_drivers_real_data" in item.keywords:
            item.add_marker(skip)


@pytest.fixture(scope="session")
def real_data_config():
    """The config named by ``RF_DRIVERS_CONFIG`` (real-data tests only)."""
    from analysis.rf_drivers.config import load_config

    config_path = os.environ.get(REAL_DATA_ENV_VAR)
    if not config_path:
        raise ValueError(f"{REAL_DATA_ENV_VAR} is not set; this fixture is for real-data tests.")
    config = load_config(Path(config_path))
    if not config.data_root.is_dir():
        raise FileNotFoundError(f"data_root of {config_path} does not exist: {config.data_root}")
    return config


# ----------------------------------------------------------------- synthetic data set
@pytest.fixture(scope="session")
def synthetic_dataset(tmp_path_factory):
    """(config, specs) of a three-session synthetic data set written to a temporary folder."""
    from analysis.rf_drivers.config import DEFAULT_CONFIG_PATH, load_config
    from analysis.rf_drivers.simulate import write_synthetic_dataset
    from rf_drivers_fixtures import synthetic_specs

    specs = synthetic_specs()
    root = tmp_path_factory.mktemp("rf_drivers_synthetic")
    config_path = write_synthetic_dataset(root, specs, load_config(DEFAULT_CONFIG_PATH))
    return load_config(config_path), specs
