"""Shared pytest fixtures for identifier tests."""
import pytest
import numpy as np
from src.identifier import ExcitationSignal, simulate_id
from src.dynamics import SystemParams


@pytest.fixture(scope="session")
def exc():
    return ExcitationSignal.build()


@pytest.fixture(scope="session")
def default_sys():
    """Nominal test system — k2 is the identification stiffness (5000 N/m)."""
    return SystemParams(m1=15.0, k1=400.0, zeta1=0.08, k2=5000.0, m2=10.0, zeta2=0.707)


@pytest.fixture(scope="session")
def sim_data(exc, default_sys):
    """Run simulate_id once per session — reused across all tests that need it."""
    return simulate_id(default_sys, exc)
