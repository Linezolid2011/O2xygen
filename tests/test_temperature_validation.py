"""Boundary validation for the public equilibrium-temperature helpers."""
import math

import numpy as np
import pytest

from o2xygen.temperature import equilibrium_temperature, temperature_series


def test_zero_flux_and_valid_regimes_are_finite():
    for regime in ("fast_rotator", "dayside", "substellar"):
        assert equilibrium_temperature(0.0, albedo=0.2, regime=regime) == 0.0
        assert equilibrium_temperature(1361.0, albedo=0.2, regime=regime) > 0.0


@pytest.mark.parametrize("kwargs", [
    {"flux_wm2": math.nan}, {"flux_wm2": math.inf}, {"flux_wm2": -1.0},
    {"albedo": math.nan}, {"albedo": -0.01}, {"albedo": 1.01},
    {"greenhouse": math.inf}, {"greenhouse": -0.1}, {"regime": "unknown"},
])
def test_scalar_rejects_invalid_inputs(kwargs):
    kwargs.setdefault("flux_wm2", 1000.0)
    with pytest.raises(ValueError):
        equilibrium_temperature(**kwargs)


def test_vector_rejects_invalid_values_instead_of_returning_nan():
    with pytest.raises(ValueError):
        temperature_series([0.0, math.nan])
    with pytest.raises(ValueError):
        temperature_series([0.0, -1.0])
    with pytest.raises(ValueError):
        temperature_series([1.0], albedo=2.0)
    np.testing.assert_array_equal(
        temperature_series([0.0, 0.0], albedo=0.3), [0.0, 0.0])
