import pytest

from evmg.config import resolve
from evmg.data.build import build


@pytest.fixture(scope="session", autouse=True)
def synthetic_data():
    """Make sure the synthetic dataset exists (built once, deterministic)."""
    if not (resolve("data/processed/synthetic") / "timeseries.csv").exists():
        build()
