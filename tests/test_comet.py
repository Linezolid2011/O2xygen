"""Focused tests for stateless water-ice comet activity."""
import math
from types import SimpleNamespace

import numpy as np
import pytest

from o2xygen.comet import (
    apply_mass_loss,
    body_vector_to_world,
    effective_jet_state,
    irradiance_from_states,
    jet_impulse,
    normalize_comet_config,
    water_ice_activity,
)
from o2xygen.constants import AU, L_SUN, SIGMA


def _config(mass=1_000.0, **changes):
    data = {"active_fraction": 0.1, "volatile_fraction": 0.5,
            "dust_to_gas": 1.0, "activity_scale": 1.0}
    data.update(changes)
    return normalize_comet_config(data, mass)


def _activity(irradiance=1361.0, radius=1_000.0, albedo=0.05,
              config=None, mass=1_000.0):
    return water_ice_activity(irradiance, radius, albedo,
                              _config(mass) if config is None else config, mass)


def test_defaults_initialize_dry_mass_without_mutating_input():
    source = {}
    got = normalize_comet_config(source, mass_kg=200.0)
    assert source == {}
    assert got == {"active_fraction": 0.1, "volatile_fraction": 0.5,
                   "dust_to_gas": 1.0, "activity_scale": 1.0,
                   "jet_anisotropy": 0.0, "jet_speed_m_s": 500.0,
                   "jet_direction": [0.0, 0.0, 1.0],
                   "meteor_shower_enabled": False, "meteor_rate_per_h": 120.0,
                   "stream_width_m": 1e9, "stream_seed": 0,
                   "dry_mass_kg": 100.0}
    assert "dry_mass_kg" not in normalize_comet_config(None)


@pytest.mark.parametrize("key,value", [
    ("active_fraction", -0.01), ("active_fraction", 1.01),
    ("volatile_fraction", -0.01), ("volatile_fraction", 1.01),
    ("dust_to_gas", -0.01), ("activity_scale", -0.01),
    ("active_fraction", math.nan), ("volatile_fraction", math.inf),
    ("dust_to_gas", -math.inf), ("activity_scale", "not-a-number"),
    ("jet_anisotropy", -0.01), ("jet_anisotropy", 1.01),
    ("jet_speed_m_s", 0.0), ("jet_speed_m_s", -1.0),
    ("jet_speed_m_s", math.inf), ("jet_direction", [0.0, 0.0, 0.0]),
    ("jet_direction", [1.0, math.nan, 0.0]), ("jet_direction", [1.0, 2.0]),
])
def test_invalid_configuration_values_are_rejected(key, value):
    with pytest.raises(ValueError):
        normalize_comet_config({key: value}, 100.0)


def test_saved_inventory_is_preserved_unless_explicitly_reset():
    saved = {"volatile_fraction": 0.25, "dry_mass_kg": 40.0}
    preserved = normalize_comet_config(saved, mass_kg=100.0)
    reset = normalize_comet_config(saved, mass_kg=100.0, reset_inventory=True)
    assert preserved["dry_mass_kg"] == 40.0
    assert preserved["volatile_fraction"] == 0.25
    assert reset["dry_mass_kg"] == 75.0
    assert saved == {"volatile_fraction": 0.25, "dry_mass_kg": 40.0}
    with pytest.raises(ValueError):
        normalize_comet_config({"dry_mass_kg": 101.0}, mass_kg=100.0)


def test_no_stars_gives_zero_total_irradiance():
    assert irradiance_from_states("comet", {"comet": [AU, 0.0, 0.0]}, []) == {
        "total": 0.0
    }


def test_irradiance_is_inverse_square_and_honors_luminosity_override():
    stars = [SimpleNamespace(name="A", luminosity_w=L_SUN),
             SimpleNamespace(name="B", luminosity_w=0.25 * L_SUN)]
    states = {"comet": (np.array([AU, 0.0, 0.0]), np.zeros(3)),
              "A": (np.zeros(3), np.zeros(3)),
              "B": (np.array([2.0 * AU, 0.0, 0.0]), np.zeros(3))}
    got = irradiance_from_states("comet", states, stars)
    assert got["A"] == pytest.approx(L_SUN / (4.0 * math.pi * AU**2))
    assert got["B"] == pytest.approx(0.25 * L_SUN / (4.0 * math.pi * AU**2))
    assert got["total"] == pytest.approx(got["A"] + got["B"])
    override = irradiance_from_states("comet", states, stars,
                                      {"A": 2.0 * L_SUN})
    assert override["A"] == pytest.approx(2.0 * got["A"])
    assert override["B"] == got["B"]


def test_zero_stellar_distance_is_an_explicit_error_even_for_zero_luminosity():
    star = SimpleNamespace(name="A", luminosity_w=0.0)
    states = {"comet": (np.zeros(3), np.zeros(3)),
              "A": (np.zeros(3), np.zeros(3))}
    with pytest.raises(ValueError, match="zero distance"):
        irradiance_from_states("comet", states, [star])


def test_one_au_water_ice_temperature_and_output_relations_are_physical():
    irradiance = L_SUN / (4.0 * math.pi * AU**2)
    got = _activity(irradiance=irradiance)
    assert 150.0 <= got["equilibrium_temperature_k"] <= 250.0
    assert got["active"] is True and got["exhausted"] is False
    assert got["gas_kg_s"] > 0.0
    assert got["dust_kg_s"] == pytest.approx(got["gas_kg_s"])
    assert got["mass_loss_kg_s"] == pytest.approx(2.0 * got["gas_kg_s"])
    radiative_power = SIGMA * got["equilibrium_temperature_k"]**4
    assert 0.0 < radiative_power < 0.95 * irradiance


def test_temperature_and_gas_loss_increase_monotonically_with_irradiance():
    results = [_activity(irradiance=flux) for flux in (1.0, 10.0, 100.0, 1361.0, 10_000.0)]
    temperatures = [result["equilibrium_temperature_k"] for result in results]
    gas_rates = [result["gas_kg_s"] for result in results]
    assert all(a < b for a, b in zip(temperatures, temperatures[1:]))
    assert all(a < b for a, b in zip(gas_rates, gas_rates[1:]))


@pytest.mark.parametrize("changes", [
    {"irradiance": 0.0}, {"radius": 0.0}, {"albedo": 1.0},
    {"config": _config(active_fraction=0.0)},
    {"config": _config(activity_scale=0.0)},
])
def test_zero_configuration_and_geometry_boundaries_have_no_loss(changes):
    got = _activity(**changes)
    assert got["active"] is False
    assert got["gas_kg_s"] == got["dust_kg_s"] == got["mass_loss_kg_s"] == 0.0
    assert got["equilibrium_temperature_k"] >= 0.0
    assert math.isfinite(got["equilibrium_temperature_k"])


def test_exhausted_inventory_has_no_loss_but_keeps_thermal_solution():
    config = _config(mass=500.0, volatile_fraction=0.0)
    got = _activity(config=config, mass=500.0)
    assert got["exhausted"] is True and got["active"] is False
    assert got["equilibrium_temperature_k"] > 150.0
    assert got["mass_loss_kg_s"] == 0.0


def test_zero_dust_to_gas_still_allows_pure_gas_loss():
    got = _activity(config=_config(dust_to_gas=0.0))
    assert got["gas_kg_s"] > 0.0
    assert got["dust_kg_s"] == 0.0
    assert got["mass_loss_kg_s"] == got["gas_kg_s"]


def test_mass_loss_is_monotonic_and_never_crosses_dry_floor():
    assert apply_mass_loss(100.0, 60.0, 2.0, 0.0) == 100.0
    assert apply_mass_loss(100.0, 60.0, 2.0, 10.0) == 80.0
    assert apply_mass_loss(100.0, 60.0, 2.0, 100.0) == 60.0
    masses = [apply_mass_loss(100.0, 60.0, 2.0, dt)
              for dt in (0.0, 1.0, 5.0, 20.0, 1e9)]
    assert all(a >= b for a, b in zip(masses, masses[1:]))
    assert min(masses) == 60.0


def test_mass_loss_rejects_negative_dt_rate_and_invalid_inventory():
    with pytest.raises(ValueError, match="dt"):
        apply_mass_loss(100.0, 60.0, 1.0, -1.0)
    with pytest.raises(ValueError, match="rate"):
        apply_mass_loss(100.0, 60.0, -1.0, 1.0)
    with pytest.raises(ValueError, match="dry_mass"):
        apply_mass_loss(100.0, 101.0, 1.0, 1.0)


@pytest.mark.parametrize("field,value", [
    ("irradiance_wm2", math.nan), ("irradiance_wm2", math.inf),
    ("radius_m", math.nan), ("albedo", math.inf),
    ("current_mass_kg", math.nan), ("current_mass_kg", math.inf),
])
def test_nonfinite_activity_inputs_are_rejected(field, value):
    arguments = {"irradiance_wm2": 1361.0, "radius_m": 1000.0,
                 "albedo": 0.05, "config": _config(), "current_mass_kg": 1000.0}
    arguments[field] = value
    with pytest.raises(ValueError, match="finite"):
        water_ice_activity(**arguments)


def test_nonfinite_positions_and_luminosities_are_rejected():
    star = SimpleNamespace(name="A", luminosity_w=math.nan)
    states = {"comet": (np.zeros(3), np.zeros(3)),
              "A": (np.array([AU, 0.0, 0.0]), np.zeros(3))}
    with pytest.raises(ValueError, match="finite"):
        irradiance_from_states("comet", states, [star])
    star.luminosity_w = L_SUN
    states["comet"] = (np.array([math.inf, 0.0, 0.0]), np.zeros(3))
    with pytest.raises(ValueError, match="finite"):
        irradiance_from_states("comet", states, [star])


def test_extremely_small_positive_flux_remains_finite_and_nonnegative():
    got = _activity(irradiance=5e-324)
    assert got["equilibrium_temperature_k"] > 0.0
    assert got["gas_kg_s"] == 0.0  # Hertz--Knudsen flux safely underflows to zero.
    assert got["active"] is False
    assert all(math.isfinite(got[key]) for key in
               ("equilibrium_temperature_k", "gas_kg_s", "dust_kg_s", "mass_loss_kg_s"))


def test_body_fixed_jet_uses_observation_spin_convention():
    assert np.allclose(body_vector_to_world(
        [1, 0, 0], {"axis": [0, 0, 1], "phase_rad": np.pi / 2}), [0, 1, 0])
    assert np.allclose(body_vector_to_world(
        [0, 0, 1], {"axis": [1, 0, 0], "phase_rad": 0}), [1, 0, 0])
    # When +X is the pole, +Y is the documented zero-meridian fallback.
    assert np.allclose(body_vector_to_world(
        [1, 0, 0], {"axis": [1, 0, 0], "phase_rad": 0}), [0, 1, 0])


def _jet_body(**changes):
    return SimpleNamespace(extra={"comet": _config(mass=1000.0, **changes)})


def test_effective_jet_recoil_has_correct_sign_and_zero_legacy_default():
    activity = {"mass_loss_kg_s": 100.0}
    spin = {"axis": [0, 0, 1], "phase_rad": 0.0}
    body = _jet_body(jet_anisotropy=0.25, jet_speed_m_s=500.0,
                     jet_direction=[1, 0, 0])
    state = effective_jet_state(body, activity, spin, 1000.0)
    assert np.allclose(state["relative_momentum_rate_kg_m_s2"],
                       [12500.0, 0.0, 0.0])
    assert np.allclose(state["recoil_acceleration_m_s2"],
                       [-12.5, 0.0, 0.0])
    assert state["applies_torque"] is False
    legacy = effective_jet_state(_jet_body(), activity, spin, 1000.0)
    assert legacy["relative_momentum_rate_kg_m_s2"] == [0.0, 0.0, 0.0]
    assert legacy["recoil_acceleration_m_s2"] == [0.0, 0.0, 0.0]


def test_jet_impulse_integrates_constant_axis_and_full_turn_cancellation():
    activity = {"mass_loss_kg_s": 100.0}
    axial = _jet_body(jet_anisotropy=1.0, jet_direction=[0, 0, 1])
    got = jet_impulse(axial, activity, activity,
                      {"axis": [0, 0, 1], "rate_rad_s": 100.0,
                       "phase_rad": 0.0}, 10.0)
    assert np.allclose(got, [0.0, 0.0, 500_000.0])
    rotating = _jet_body(jet_anisotropy=1.0, jet_direction=[1, 0, 0])
    period = 8.0
    got = jet_impulse(rotating, activity, activity,
                      {"axis": [0, 0, 1], "rate_rad_s": 2 * np.pi / period,
                       "phase_rad": 0.0}, period)
    assert np.allclose(got, np.zeros(3), atol=1e-9)
    half = jet_impulse(rotating, activity, activity,
                       {"axis": [0, 0, 1], "rate_rad_s": 2 * np.pi / period,
                        "phase_rad": 0.0}, period / 2)
    assert np.allclose(half, [0.0, 200_000.0 * 2 / np.pi, 0.0], rtol=1e-12)
    # Rising production does NOT commute with rotation averaging.  With unit
    # speed, q(t)=25t and omega=pi/2 over 4 s, the analytic Y impulse is -200/pi.
    rising = _jet_body(jet_anisotropy=1.0, jet_speed_m_s=1.0,
                       jet_direction=[1, 0, 0])
    varying = jet_impulse(rising, {"mass_loss_kg_s": 0.0},
                          {"mass_loss_kg_s": 100.0},
                          {"axis": [0, 0, 1], "rate_rad_s": np.pi / 2,
                           "phase_rad": 0.0}, 4.0)
    assert np.allclose(varying, [0.0, -200.0 / np.pi, 0.0], rtol=1e-12)
