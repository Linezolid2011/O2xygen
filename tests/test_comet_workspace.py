"""Comet activity coupled to the authoritative N-body workspace."""
import sys
from pathlib import Path

import numpy as np
import pytest

from o2xygen.comet import normalize_comet_config, tail_activity_state
from o2xygen.constants import AU, DAY, G, L_SUN, M_EARTH, M_SUN
from o2xygen.system import BODY, COMET, STAR, Body, System
from o2xygen import world as world_mod
from o2xygen.wind import WindLedger

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "server"))
from workspace import Workspace


def comet_system(*, with_planet=True, with_star=True, volatile_fraction=0.5,
                 jet=False):
    system = System("comet-test", origin="star" if with_star else None)
    if with_star:
        system.add(Body("star", STAR, mass_kg=M_SUN, luminosity_w=L_SUN))
    mass = 1.0e12
    speed = np.sqrt(G * M_SUN / AU) if with_star else 1000.0
    config = {"volatile_fraction": volatile_fraction}
    if jet:
        config.update({"jet_anisotropy": 1.0, "jet_speed_m_s": 500.0,
                       "jet_direction": [0.0, 0.0, 1.0]})
    system.add(Body(
        "comet", COMET, mass_kg=mass,
        pos0=np.array([AU, 0.0, 0.0]), vel0=np.array([0.0, speed, 0.0]),
        radius_m=1000.0, albedo=0.04,
        extra={"comet": normalize_comet_config(config, mass_kg=mass)}))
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


def test_directed_ejection_ledger_closes_linear_and_angular_momentum():
    ledger = WindLedger()
    old_mass, new_mass = 1000.0, 900.0
    old_v = np.array([10.0, 0.0, 0.0])
    J = np.array([0.0, 100.0, 0.0])
    new_v = old_v - J / new_mass
    eject_v = old_v + J / (old_mass - new_mass)
    position = np.array([2.0, 3.0, 4.0])
    ledger.record(0.0, [old_mass], [position], [old_v], [new_mass],
                  [eject_v])
    assert np.allclose(ledger.momentum_kg_m_s + new_mass * new_v,
                       old_mass * old_v)
    assert np.allclose(
        ledger.angular_momentum_kg_m2_s + new_mass * np.cross(position, new_v),
        old_mass * np.cross(position, old_v))
    assert np.isclose(ledger.mass_kg, 100.0)


@pytest.mark.parametrize("integrator", ["ias15", "whfast"])
def test_axial_jet_kicks_comet_opposite_ejecta_and_closes_momentum(integrator):
    ws = Workspace(comet_system(jet=True, with_planet=False),
                   integrator=integrator)
    initial_p = ws.state_at(None)["conservation"]["total"]["momentum_kg_m_s"]
    initial_l = ws.state_at(None)["conservation"]["total"]["angular_momentum_kg_m2_s"]
    ws.advance_to(1.0)
    particle = ws.sim.sim.particles[ws.sim._index["comet"]]
    assert particle.vz < 0.0
    assert ws.sim.wind.momentum_kg_m_s[2] > 0.0
    total = ws.state_at(None)["conservation"]["total"]
    assert np.allclose(total["momentum_kg_m_s"], initial_p, rtol=0, atol=1.0)
    assert np.allclose(total["angular_momentum_kg_m2_s"], initial_l,
                       rtol=0, atol=max(1.0, max(abs(x) for x in initial_l) * 1e-12))


def test_no_jet_configuration_matches_legacy_path_bit_for_bit():
    legacy_system = comet_system()
    modern_system = comet_system()
    for key in ("jet_anisotropy", "jet_speed_m_s", "jet_direction"):
        legacy_system.bodies["comet"].extra["comet"].pop(key)
    legacy = Workspace(legacy_system)
    modern = Workspace(modern_system)
    legacy.advance_to(10.0)
    modern.advance_to(10.0)
    for name in legacy_system.bodies:
        lr = legacy.sim.live_state()[name]
        mr = modern.sim.live_state()[name]
        assert np.array_equal(lr[0], mr[0])
        assert np.array_equal(lr[1], mr[1])
    assert legacy.sim.wind.to_dict() == modern.sim.wind.to_dict()


def test_recoil_velocity_and_wind_survive_checkpoint_restore_and_save(tmp_path):
    ws = Workspace(comet_system(jet=True))
    boundary_days = ws.sim.checkpoint_every_s / 86400.0
    ws.advance_to(boundary_days)
    expected = ws.state_at(None)
    ws.advance_to(150.0)
    historical = ws.state_at(boundary_days)
    assert np.allclose(historical["bodies"]["comet"]["v"],
                       expected["bodies"]["comet"]["v"], rtol=0, atol=1e-12)
    assert historical["conservation"]["wind"]["momentum_kg_m_s"] == pytest.approx(
        expected["conservation"]["wind"]["momentum_kg_m_s"], rel=1e-12)
    path = world_mod.save_world(ws.snapshot_for_save(), tmp_path / "jet")
    loaded = world_mod.load_world(path)
    cfg = loaded.bodies["comet"].extra["comet"]
    assert cfg["jet_anisotropy"] == 1.0
    assert cfg["jet_speed_m_s"] == 500.0
    assert cfg["jet_direction"] == [0.0, 0.0, 1.0]
    restored = Workspace(loaded)
    assert np.allclose(restored.sim.live_state()["comet"][1],
                       ws.sim.live_state()["comet"][1], rtol=0, atol=1e-12)
    assert restored.sim.wind.momentum_kg_m_s == pytest.approx(
        ws.sim.wind.momentum_kg_m_s, rel=1e-12)


@pytest.mark.parametrize("integrator", ["ias15", "whfast"])
def test_dry_inventory_truncation_caps_jet_impulse_to_actual_loss(integrator):
    ws = Workspace(comet_system(with_planet=False, volatile_fraction=1e-8,
                                jet=True), integrator=integrator)
    old_mass = particle_mass(ws, "comet")
    ws.advance_to(1.0)
    new_mass = particle_mass(ws, "comet")
    dm = old_mass - new_mass
    expected_vz = -500.0 * dm / new_mass
    particle = ws.sim.sim.particles[ws.sim._index["comet"]]
    assert particle.vz == pytest.approx(expected_vz, rel=1e-9)
    assert ws.sim.wind.momentum_kg_m_s[2] == pytest.approx(500.0 * dm,
                                                            rel=1e-9)


@pytest.mark.parametrize("integrator", ["ias15", "whfast"])
def test_rotating_jet_history_uses_checkpoint_spin_not_future_phase(integrator):
    system = comet_system(jet=True, with_planet=False)
    body = system.bodies["comet"]
    cfg = dict(body.extra["comet"])
    cfg["jet_direction"] = [1.0, 0.0, 0.0]
    body.extra["comet"] = normalize_comet_config(cfg, body.mass_kg)
    body.set_spin_vector([0.0, 0.0, 2.0 * np.pi / (3.0 * 86400.0)],
                         phase_rad=0.0)
    ws = Workspace(system, integrator=integrator)
    ws.advance_to(4.0)
    expected = ws.state_at(None)
    ws.advance_to(10.0)
    historical = ws.state_at(4.0)
    assert np.allclose(historical["bodies"]["comet"]["v"],
                       expected["bodies"]["comet"]["v"], rtol=0, atol=1e-9)
    assert np.allclose(historical["conservation"]["wind"]["momentum_kg_m_s"],
                       expected["conservation"]["wind"]["momentum_kg_m_s"],
                       rtol=0, atol=1e-3)
    assert historical["spins"]["comet"]["phase_rad"] == pytest.approx(
        expected["spins"]["comet"]["phase_rad"], abs=1e-12)
