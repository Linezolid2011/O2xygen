"""Comet activity coupled to the authoritative N-body workspace."""
import sys
from pathlib import Path

import numpy as np
import pytest

from o2xygen.comet import normalize_comet_config, tail_activity_state
from o2xygen.constants import AU, DAY, G, L_SUN, M_EARTH, M_SUN
from o2xygen.system import BODY, COMET, STAR, Body, System
from o2xygen import world as world_mod

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "server"))
from workspace import Workspace


def comet_system(*, with_planet=True, with_star=True, volatile_fraction=0.5):
    system = System("comet-test", origin="star" if with_star else None)
    if with_star:
        system.add(Body("star", STAR, mass_kg=M_SUN, luminosity_w=L_SUN))
    mass = 1.0e12
    speed = np.sqrt(G * M_SUN / AU) if with_star else 1000.0
    system.add(Body(
        "comet", COMET, mass_kg=mass,
        pos0=np.array([AU, 0.0, 0.0]), vel0=np.array([0.0, speed, 0.0]),
        radius_m=1000.0, albedo=0.04,
        extra={"comet": normalize_comet_config(
            {"volatile_fraction": volatile_fraction}, mass_kg=mass)}))
    if with_planet:
        system.add(Body(
            "planet", BODY, mass_kg=M_EARTH,
            pos0=np.array([-AU, 0.0, 0.0]), vel0=np.array([0.0, -speed, 0.0]),
            radius_m=6.371e6, albedo=0.2))
    return system


def particle_mass(ws, name):
    return float(ws.sim.sim.particles[ws.sim._index[name]].m)


def test_mass_loss_couples_to_nbody_wind_and_never_touches_plain_body():
    ws = Workspace(comet_system())
    initial = particle_mass(ws, "comet")
    planet_initial = particle_mass(ws, "planet")
    ws.advance_to(1.0)
    current = particle_mass(ws, "comet")
    assert current < initial
    assert particle_mass(ws, "planet") == planet_initial
    assert ws.sim.wind.mass_kg == pytest.approx(initial - current, rel=1e-12)
    snap = ws.state_at(None)
    assert snap["bodies"]["comet"]["m"] == current
    assert snap["comets"]["comet"]["active"] is True
    assert snap["comets"]["comet"]["mass_loss_kg_s"] > 0.0
    assert "planet" not in snap["comets"]


def test_checkpoint_restored_mass_loss_is_repeatable_and_non_destructive():
    ws = Workspace(comet_system())
    ws.advance_to(10.0)
    live_t = ws.sim.t_s
    live_mass = particle_mass(ws, "comet")
    a = ws.state_at(4.0)
    b = ws.state_at(4.0)
    assert a["bodies"]["comet"]["m"] == b["bodies"]["comet"]["m"]
    assert np.array_equal(a["bodies"]["comet"]["p"], b["bodies"]["comet"]["p"])
    assert a["bodies"]["comet"]["m"] < 1.0e12
    assert ws.sim.t_s == live_t
    assert particle_mass(ws, "comet") == live_mass

    # Regression from independent review: a 50 d checkpoint used to capture
    # REBOUND before the enclosing activity substep's mass/wind event.  A later
    # query then lost the small interval around that boundary.
    ws.advance_to(100.0)
    expected_mass = particle_mass(ws, "comet")
    expected_wind = ws.sim.wind.mass_kg
    ws.advance_to(150.0)
    historical = ws.state_at(100.0)
    assert historical["bodies"]["comet"]["m"] == pytest.approx(
        expected_mass, rel=1e-12)
    assert historical["conservation"]["wind"]["mass_kg"] == pytest.approx(
        expected_wind, rel=1e-12)


def test_current_mass_and_dry_inventory_survive_save_round_trip(tmp_path):
    ws = Workspace(comet_system())
    ws.advance_to(5.0)
    expected = particle_mass(ws, "comet")
    saved = ws.snapshot_for_save()
    path = world_mod.save_world(saved, tmp_path / "comet")
    loaded = world_mod.load_world(path)
    body = loaded.bodies["comet"]
    assert loaded.bodies["comet"].kind == COMET
    assert body.mass_kg == pytest.approx(expected, rel=1e-14)
    assert body.extra["comet"]["dry_mass_kg"] == pytest.approx(5.0e11)
    assert body.mass_kg < 1.0e12


def test_tiny_volatile_inventory_exhausts_to_dry_remnant_without_negative_mass():
    ws = Workspace(comet_system(volatile_fraction=1e-8))
    dry = 1.0e12 * (1.0 - 1e-8)
    ws.advance_to(1.0)
    assert particle_mass(ws, "comet") == dry
    state = ws.state_at(None)["comets"]["comet"]
    assert state["exhausted"] is True
    assert state["active"] is False
    assert state["mass_loss_kg_s"] == 0.0
    assert state["dust_tail"]["length_m"] == 0.0
    ws.advance_to(2.0)
    assert particle_mass(ws, "comet") == dry


def test_starless_comet_is_inert_and_json_safe():
    ws = Workspace(comet_system(with_star=False, with_planet=False))
    ws.advance_to(1.0)
    assert particle_mass(ws, "comet") == 1.0e12
    state = ws.state_at(None)["comets"]["comet"]
    assert state["irradiance_wm2"] == 0.0
    assert state["active"] is False
    assert state["ion_tail"]["brightness"] == 0.0


def tail_body(with_observer=False):
    system = comet_system(with_planet=False)
    body = system.bodies["comet"]
    states = system.initial_states()
    observer = np.array([2.0 * AU, 0.0, 0.0]) if with_observer else None
    return tail_activity_state(body, states, system.stars(),
                               observer_position=observer)


def test_single_star_tail_direction_curvature_lengths_and_phase_are_finite():
    state = tail_body(with_observer=True)
    assert np.allclose(state["dust_tail"]["direction"], [1.0, 0.0, 0.0],
                       atol=1e-12)
    # Ion wind is radial with a small relative-orbit aberration, not exactly
    # the dust direction; dust curvature lags the +Y orbital motion.
    assert state["ion_tail"]["direction"][0] > 0.99
    assert state["ion_tail"]["direction"][1] < 0.0
    assert state["dust_tail"]["curve_m"][1] < 0.0
    for part in ("dust_tail", "ion_tail"):
        assert state[part]["length_m"] > 0.0
        assert state[part]["width_m"] > 0.0
        assert np.all(np.isfinite(state[part]["curve_m"]))
        assert state[part]["brightness"] > 0.0
    assert state["coma"]["radius_m"] > 1000.0


def test_multi_star_resultant_tail_has_no_per_star_duplicates_or_nan():
    system = comet_system(with_planet=False)
    system.add(Body("star2", STAR, mass_kg=M_SUN, luminosity_w=0.5 * L_SUN,
                    pos0=np.array([0.0, 2.0 * AU, 0.0])))
    body = system.bodies["comet"]
    state = tail_activity_state(body, system.initial_states(), system.stars())
    for part in ("dust_tail", "ion_tail"):
        assert np.linalg.norm(state[part]["direction"]) == pytest.approx(1.0)
        assert np.all(np.isfinite(state[part]["curve_m"]))
        assert np.isfinite(state[part]["brightness"])
