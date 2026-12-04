"""Regression tests for workspace cadence, budgets and historical spin state."""
import sys
from pathlib import Path

import numpy as np
import pytest

from o2xygen.constants import AU, DAY, L_SUN, M_EARTH, M_SUN, R_SUN
from o2xygen.system import BODY, STAR, Body, System

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "server"))
import workspace as workspace_mod
from workspace import Workspace


def spin_system():
    system = System("spin-history", origin="star")
    system.add(Body(
        "star", STAR, mass_kg=M_SUN, radius_m=R_SUN,
        luminosity_w=L_SUN, spin_rate_rad_s=2.0e-6, spin_phase_rad=0.4,
        extra={"love_k2": 0.02, "tidal_dt_s": 100.0}))
    system.add(Body(
        "planet", BODY, mass_kg=M_EARTH,
        pos0=np.array([AU, 0.0, 0.0]),
        vel0=np.array([0.0, np.sqrt(6.67430e-11 * M_SUN / AU), 0.0]),
        radius_m=6.371e6, spin_rate_rad_s=1.0e-3, spin_phase_rad=0.2,
        # A large lag makes the historical spin measurably different at the
        # two checkpoints without changing the checkpoint semantics.
        extra={"love_k2": 0.3, "tidal_dt_s": 1.0e12}))
    return system


def flux_system():
    system = System("budget", origin="star")
    system.add(Body("star", STAR, mass_kg=M_SUN, radius_m=R_SUN,
                    luminosity_w=L_SUN))
    system.add(Body("planet", BODY, mass_kg=M_EARTH,
                    pos0=np.array([AU, 0.0, 0.0]),
                    vel0=np.array([0.0, 3.0e4, 0.0]), radius_m=6.371e6))
    return system


def test_stellar_tidal_operators_ignore_unequal_partitions(monkeypatch):
    ws = Workspace(System("cadence"), grid_getter=None)
    monkeypatch.setattr(workspace_mod, "EVOLVE_CADENCE_S", 30.0 * DAY)
    monkeypatch.setattr(workspace_mod, "TIDE_CADENCE_S", 10.0 * DAY)
    monkeypatch.setattr(Workspace, "_integrate",
                        staticmethod(lambda sim, t_s, record: setattr(sim, "t", t_s)))
    stops = []
    monkeypatch.setattr(ws, "_apply_tides",
                        lambda sim, t0, t1, spins, radii=None: stops.append((t0, t1)))

    def run(end_days):
        nonlocal stops
        stops = []
        snap = ws.sim._snapshot()
        raw = ws.sim._restore(snap, 0.0)
        spins = ws._spin_map(0.0)
        wind = snap[3].copy()
        previous = 0.0
        for end in end_days:
            target = end * DAY
            ws._evolve_sim_between(raw, previous, target,
                                   spins=spins, wind=wind)
            previous = target
        return stops

    expected = [(0.0, 10.0 * DAY), (10.0 * DAY, 20.0 * DAY)]
    assert run([20.0]) == expected
    assert run([10.0, 20.0]) == expected
    # A non-boundary first chunk must not consume part of the pending torque.
    assert run([7.0, 20.0]) == expected


def test_long_span_cadence_budget_prevents_million_loop_requests(monkeypatch):
    ws = Workspace(System("long-budget"), grid_getter=None)
    monkeypatch.setattr(workspace_mod, "MAX_EVOLUTION_STOPS", 200)
    snap = ws.sim._snapshot()
    raw = ws.sim._restore(snap, 0.0)
    with pytest.raises(workspace_mod.IntegrateBudgetExceeded, match="cadence stops"):
        ws._evolve_sim_between(raw, 0.0, 1.0e6 * 365.25 * DAY,
                               spins=ws._spin_map(0.0), wind=snap[3].copy())
    assert raw.t == 0.0


def test_future_state_query_enforces_integration_budget(monkeypatch):
    ws = Workspace(flux_system(), grid_getter=None)
    monkeypatch.setattr(workspace_mod, "MAX_INTEGRATE_STEPS", 10)
    ws.sim.dt_s = DAY
    ws.sim.sim.dt = DAY
    with pytest.raises(workspace_mod.IntegrateBudgetExceeded, match="query"):
        ws.state_at(10.0)
    assert ws.sim.t_s == 0.0


def test_flux_series_enforces_cumulative_integration_budget(monkeypatch):
    ws = Workspace(flux_system(), grid_getter=None)
    monkeypatch.setattr(workspace_mod, "MAX_INTEGRATE_STEPS", 10)
    ws.sim.dt_s = DAY
    ws.sim.sim.dt = DAY
    # Each of the two sampling intervals needs only six steps, but the series
    # as a whole needs eleven and must be rejected before doing any work.
    with pytest.raises(workspace_mod.IntegrateBudgetExceeded, match="flux series"):
        ws.flux_series_forward("planet", 10.0, 3)
    assert ws.sim.t_s == 0.0


def test_all_body_checkpoint_spins_reproduce_historical_state():
    ws = Workspace(spin_system(), grid_getter=None)
    boundary_days = ws.sim.checkpoint_every_s / DAY
    ws.advance_to(boundary_days)
    expected = ws.state_at(None)["spins"]
    ws.advance_to(2.0 * boundary_days)
    assert ws.state_at(None)["spins"]["planet"]["phase_rad"] != pytest.approx(
        expected["planet"]["phase_rad"])

    historical = ws.state_at(boundary_days)["spins"]
    assert set(historical) == {"star", "planet"}
    for name in ("star", "planet"):
        assert historical[name]["rate_rad_s"] == pytest.approx(
            expected[name]["rate_rad_s"], rel=1e-12)
        assert historical[name]["phase_rad"] == pytest.approx(
            expected[name]["phase_rad"], abs=1e-12)
        assert np.allclose(historical[name]["axis"], expected[name]["axis"],
                           rtol=0, atol=1e-12)


def test_pre_epoch_query_rewinds_spin_with_signed_time():
    system = System("rewind")
    system.add(Body("body", BODY, mass_kg=M_EARTH, radius_m=6.371e6,
                    spin_rate_rad_s=2.0 * np.pi / (10.0 * DAY),
                    spin_phase_rad=0.3))
    ws = Workspace(system, grid_getter=None)
    ws.advance_to(2.0)
    live_t = ws.sim.t_s
    expected = (0.3 - 2.0 * 2.0 * np.pi / 10.0) % (2.0 * np.pi)
    state = ws.state_at(-2.0)
    assert state["spins"]["body"]["phase_rad"] == pytest.approx(expected)
    assert ws.sim.t_s == live_t


def test_empty_world_supports_negative_queries_without_moving_live_clock():
    ws = Workspace(System("empty"), grid_getter=None)
    ws.advance_to(3.0)
    live_t = ws.sim.t_s
    state = ws.state_at(-2.0)
    assert state["t_days"] == pytest.approx(-2.0)
    assert state["bodies"] == {}
    assert state["spins"] == {}
    assert state["conservation"]["total"]["barycenter_m"] is None
    assert ws.sim.t_s == live_t
