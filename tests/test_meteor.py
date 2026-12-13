"""Deterministic meteoroid-stream encounters and live event contracts."""
from types import SimpleNamespace

import numpy as np
import pytest

from o2xygen.constants import AU, G, M_SUN
from o2xygen.meteor import meteor_shower_state, normalize_meteoroid_config


# E×N=U; the test radiant (+world X) is exactly at the observer's zenith.
BASIS = (np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0]),
         np.array([1.0, 0.0, 0.0]))


def config(**changes):
    raw = {"meteor_shower_enabled": True, "meteor_rate_per_h": 7200.0,
           "stream_width_m": 1e9, "stream_seed": 7}
    raw.update(changes)
    return normalize_meteoroid_config(raw)


def world(*, host_far=False, atmosphere=True, comet_speed_factor=1.0,
          cfg=None, host_spin=None):
    star = SimpleNamespace(name="S", mass_kg=M_SUN)
    comet = SimpleNamespace(name="C", extra={"comet": cfg or config()})
    host = SimpleNamespace(name="P")
    speed = np.sqrt(G * M_SUN / AU)
    host_p = np.array([10.0 * AU, 0.0, 0.0]) if host_far else np.array([0.0, AU, 0.0])
    states = {
        "S": (np.zeros(3), np.zeros(3)),
        "C": (np.array([AU, 0.0, 0.0]), np.array([0.0, speed * comet_speed_factor, 0.0])),
        # A stationary host makes the encounter's relative velocity unambiguous.
        "P": (host_p, np.zeros(3)),
    }
    return comet, host, states, [star], atmosphere, host_spin


def call(parts, t_s=0.0):
    comet, host, states, stars, atmosphere, host_spin = parts
    return meteor_shower_state(
        comet, host, states, stars, states["P"][0], BASIS,
        host_spin or {"axis": [0, 0, 1], "rate_rad_s": 0.0},
        t_s, has_atmosphere=atmosphere)


def test_old_comet_config_disables_meteor_stream_by_default():
    got = normalize_meteoroid_config(None)
    assert got == {"meteor_shower_enabled": False, "meteor_rate_per_h": 120.0,
                   "stream_width_m": 1e9, "stream_seed": 0}
    assert call(world(cfg=got))["enabled"] is False


@pytest.mark.parametrize("raw", [
    {"meteor_shower_enabled": 1}, {"meteor_rate_per_h": -1},
    {"meteor_rate_per_h": 100001}, {"meteor_rate_per_h": np.nan},
    {"stream_width_m": 0}, {"stream_width_m": np.inf},
    {"stream_seed": True}, {"stream_seed": 1.5}, {"stream_seed": 2**31},
])
def test_invalid_stream_config_is_rejected(raw):
    with pytest.raises(ValueError):
        normalize_meteoroid_config(raw)


def test_comet_normalizer_persists_optional_stream_fields_without_inventory_reset():
    from o2xygen.comet import normalize_comet_config
    got = normalize_comet_config({"volatile_fraction": 0.4,
                                  "meteor_shower_enabled": True,
                                  "meteor_rate_per_h": 300.0,
                                  "stream_width_m": 2e9,
                                  "stream_seed": 99}, mass_kg=1e12)
    assert got["dry_mass_kg"] == 6e11
    assert got["meteor_shower_enabled"] is True
    assert got["meteor_rate_per_h"] == 300.0
    assert got["stream_width_m"] == 2e9
    assert got["stream_seed"] == 99


def test_direct_encounter_has_expected_distance_rate_speed_and_radiant():
    got = call(world())
    assert got["enabled"] and got["active"] and got["encounter"]
    assert got["reference_star"] == "S"
    assert got["distance_m"] < 100.0
    assert got["rate_per_h"] == pytest.approx(7200.0, rel=1e-6)
    expected = np.sqrt(G * M_SUN / AU)
    assert got["entry_speed_m_s"] == pytest.approx(expected, rel=1e-6)
    assert np.allclose(got["radiant_world"], [1, 0, 0], atol=1e-8)
    assert np.allclose(got["radiant_enu"], [0, 0, 1], atol=1e-8)


def test_narrow_stream_between_coarse_samples_is_refined_not_missed():
    parts = world(cfg=config(stream_width_m=1e5))
    theta = np.pi / 1024.0       # exactly between two coarse ellipse samples
    parts[2]["P"] = (np.array([AU * np.cos(theta), AU * np.sin(theta), 0.0]),
                     np.zeros(3))
    got = call(parts)
    assert got["distance_m"] < 1e-3
    assert got["rate_per_h"] == pytest.approx(7200.0, rel=1e-12)


def test_no_atmosphere_preserves_encounter_but_has_no_luminous_events():
    got = call(world(atmosphere=False))
    assert got["encounter"] is True
    assert got["active"] is False
    assert got["events"] == []


def test_far_host_and_zero_rate_have_no_encounter():
    assert call(world(host_far=True))["encounter"] is False
    got = call(world(cfg=config(meteor_rate_per_h=0.0)))
    assert got["encounter"] is False and got["active"] is False


def test_unbound_comet_is_safe_and_disabled():
    got = call(world(comet_speed_factor=2.0))
    assert got["active"] is False and got["events"] == []
    assert np.all(np.isfinite(got["radiant_world"]))


def test_event_table_is_reproducible_and_changes_with_window_or_seed():
    a, b = call(world()), call(world())
    assert a["events"] == b["events"]
    assert a["events"] != call(world(), t_s=60.0)["events"]
    assert a["events"] != call(world(cfg=config(stream_seed=8)))["events"]


def test_events_are_bounded_unit_orthogonal_and_leave_radiant():
    got = call(world())
    events = got["events"]
    assert 0 < len(events) <= 128
    radiant = np.asarray(got["radiant_enu"])
    for event in events:
        start = np.asarray(event["start_direction_enu"])
        travel = np.asarray(event["travel_direction_enu"])
        assert 0.0 <= event["start_s"] < 60.0
        assert 0.25 <= event["duration_s"] <= 1.3
        assert np.linalg.norm(start) == pytest.approx(1.0)
        assert np.linalg.norm(travel) == pytest.approx(1.0)
        assert np.dot(start, travel) == pytest.approx(0.0, abs=1e-12)
        assert np.dot(travel, radiant) < 0.0
        assert event["angular_speed_rad_s"] > 0.0
        assert 0.0 < event["brightness"] <= 1.0


def test_surface_spin_enters_topocentric_entry_velocity():
    spin = {"axis": [0, 0, 1], "rate_rad_s": 2.0 * np.pi / 86400.0}
    comet, host, states, stars, atmosphere, host_spin = world(host_spin=spin)
    observer = states["P"][0] + np.array([6.0e6, 0.0, 0.0])
    got = meteor_shower_state(comet, host, states, stars, observer, BASIS,
                              host_spin, 0.0, has_atmosphere=True)
    stationary = call(world())
    assert got["entry_speed_m_s"] != pytest.approx(stationary["entry_speed_m_s"])


def test_invalid_state_and_observer_inputs_fail_clearly():
    comet, host, states, stars, atmosphere, host_spin = world()
    states["C"] = (np.array([np.nan, 0.0, 0.0]), np.zeros(3))
    with pytest.raises(ValueError, match="finite"):
        call((comet, host, states, stars, atmosphere, host_spin))
