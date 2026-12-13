"""HTTP-handler-level comet creation, editing and live observation contracts."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "server"))

from o2xygen.comet import normalize_comet_config
from o2xygen.constants import AU, G, M_EARTH, M_SUN, R_EARTH_MEAN
from o2xygen.system import BODY, COMET, STAR, Body, System
from o2xygen import world as world_mod
from workspace import Workspace


def isolated_world():
    system = System("API彗星", origin="S")
    system.add(Body("S", STAR, mass_kg=M_SUN, luminosity_w=3.828e26))
    speed = np.sqrt(G * M_SUN / AU)
    system.add(Body("P", BODY, mass_kg=M_EARTH,
                    pos0=np.array([-AU, 0.0, 0.0]),
                    vel0=np.array([0.0, -speed, 0.0]),
                    radius_m=R_EARTH_MEAN, albedo=0.2))
    system.add(Body("Q", BODY, mass_kg=M_EARTH,
                    pos0=np.array([0.0, 2.0 * AU, 0.0]),
                    vel0=np.array([-speed / np.sqrt(2.0), 0.0, 0.0]),
                    radius_m=R_EARTH_MEAN, albedo=0.2))
    mass = 1.0e12
    system.add(Body("C", COMET, mass_kg=mass,
                    pos0=np.array([AU, 0.0, 0.0]),
                    vel0=np.array([0.0, speed, 0.0]),
                    radius_m=1000.0, albedo=0.04,
                    extra={"comet": normalize_comet_config({}, mass)}))
    system.observation_points = [
        {"name": "O", "body": "P", "latitude_deg": 0.0, "longitude_deg": 0.0}]
    return system


@pytest.fixture
def comet_app(tmp_path, monkeypatch):
    import app
    for key in ("SYSTEM", "WS", "CURRENT_WORLD"):
        monkeypatch.setattr(app, key, getattr(app, key))
    system = isolated_world()
    monkeypatch.setattr(app, "WORLDS_DIR", tmp_path)
    monkeypatch.setattr(app, "SYSTEM", system)
    monkeypatch.setattr(app, "WS", Workspace(system))
    monkeypatch.setattr(app, "CURRENT_WORLD", "API彗星")
    monkeypatch.setattr(app, "_evolution_active", lambda: False)
    world_mod.save_world(system, app._world_path("API彗星"))
    return app


def test_add_comet_draft_and_commit_uses_schema_v4(comet_app):
    app = comet_app
    draft = {"name": "新彗星", "kind": "comet", "placement": "direct",
             "mass_value": 1e12, "mass_unit": "kg",
             "radius_value": 2.0, "radius_unit": "km", "albedo": 0.04,
             "spin_period_h": 8.0, "spin_phase_deg": 0.0,
             "spin_axis": [0, 0, 1], "x_au": 2.0, "y_au": 0.0, "z_au": 0.0,
             "speed_km_s": 20.0, "speed_azimuth_deg": 90.0,
             "speed_elevation_deg": 0.0,
             "comet": {"active_fraction": 0.2, "volatile_fraction": 0.4,
                       "dust_to_gas": 0.7, "activity_scale": 1.3}}
    preview = app.api_add_body_preview(draft)
    assert preview["kind"] == COMET and preview["mass_kg"] == 1e12
    result = app.api_add_body({**draft, "confirm": True})
    assert result["body"]["kind_label"] == "彗星"
    body = app.SYSTEM.bodies["新彗星"]
    assert body.kind == COMET
    assert body.extra["comet"]["active_fraction"] == 0.2
    assert body.extra["comet"]["dry_mass_kg"] == pytest.approx(6e11)
    raw = json.loads(app._world_path("API彗星").read_text(encoding="utf-8"))
    assert raw["version"] == 4


def test_activity_safe_edit_does_not_reset_current_inventory(comet_app):
    app = comet_app
    app.WS.advance_to(1.0)
    current = app.WS.state_at(None)["bodies"]["C"]["m"]
    assert current < 1e12
    old = app.SYSTEM.bodies["C"].extra["comet"]
    dry = old["dry_mass_kg"]
    wind_before = app.WS.sim.wind.mass_kg
    result = app.api_body_edit({
        "name": "C", "albedo": 0.04,
        "color_rgb": [0.7, 0.8, 0.9], "spin_period_h": 0.0,
        "spin_phase_deg": 0.0, "spin_axis": [0, 0, 1], "atmosphere": None,
        "comet": {"active_fraction": old["active_fraction"],
                  "volatile_fraction": old["volatile_fraction"],
                  "dust_to_gas": old["dust_to_gas"], "activity_scale": 2.0,
                  "jet_anisotropy": 0.25, "jet_speed_m_s": 600.0,
                  "jet_direction": [1.0, 0.0, 0.0],
                  "meteor_shower_enabled": True, "meteor_rate_per_h": 240.0,
                  "stream_width_m": 1e8, "stream_seed": 42}})
    new = result["body"]["extra"]["comet"]
    assert new["activity_scale"] == 2.0
    assert new["jet_anisotropy"] == 0.25
    assert new["jet_speed_m_s"] == 600.0
    assert new["jet_direction"] == [1.0, 0.0, 0.0]
    assert new["meteor_shower_enabled"] is True
    assert new["meteor_rate_per_h"] == 240.0
    assert new["stream_width_m"] == 1e8
    assert new["stream_seed"] == 42
    assert new["dry_mass_kg"] == dry
    assert app.WS.state_at(None)["bodies"]["C"]["m"] == current
    assert app.WS.sim.wind.mass_kg == wind_before
    with pytest.raises(app.HttpError) as error:
        app.api_body_edit({
            "name": "C", "mass_kg": current, "albedo": 0.04,
            "color_rgb": [0.7, 0.8, 0.9], "spin_period_h": 0.0,
            "spin_phase_deg": 0.0, "spin_axis": [0, 0, 1], "atmosphere": None,
            "comet": {"volatile_fraction": "not-a-number"}})
    assert error.value.status == 400


def test_live_observation_contains_authoritative_comet_tail_state(comet_app):
    app = comet_app
    data = app.api_get_observation({"name": ["O"]})
    assert data["meteor_showers"] == []       # legacy config is opt-in
    comet = next(b for b in data["bodies"] if b["kind"] == COMET)
    assert comet["name"] == "C"
    assert comet["comet"]["active"] is True
    assert comet["comet"]["model"] == "water_ice_hk_v1"
    assert comet["comet"]["jet"]["anisotropy"] == 0.0
    assert comet["comet"]["jet"]["recoil_acceleration_m_s2"] == [0.0, 0.0, 0.0]
    assert comet["comet"]["coma"]["radius_m"] > 0.0
    for tail in ("dust_tail", "ion_tail"):
        assert comet["comet"][tail]["length_m"] > 0.0
        assert np.linalg.norm(comet["comet"][tail]["direction"]) == pytest.approx(1.0)
        assert np.all(np.isfinite(comet["comet"][tail]["curve_m"]))
    plain = next(b for b in data["bodies"] if b["kind"] == BODY)
    assert "comet" not in plain


def test_comet_atmosphere_is_rejected_by_apis_and_world_schema(comet_app):
    from o2xygen.atmosphere import default_atmosphere
    app = comet_app
    atmosphere = default_atmosphere()
    current = app.WS.state_at(None)["bodies"]["C"]["m"]
    with pytest.raises(app.HttpError) as error:
        app.api_body_edit({
            "name": "C", "mass_kg": current, "albedo": 0.04,
            "color_rgb": [0.7, 0.8, 0.9], "spin_period_h": 0.0,
            "spin_phase_deg": 0.0, "spin_axis": [0, 0, 1],
            "atmosphere": atmosphere})
    assert error.value.status == 400
    with pytest.raises(app.HttpError) as error:
        app.api_body_preview({"name": "C", "atmosphere": atmosphere})
    assert error.value.status == 400
    with pytest.raises(app.HttpError):
        app._atmosphere_input("C")
    with pytest.raises(app.HttpError) as error:
        app.api_add_body_preview({
            "name": "bad-atm", "kind": "comet", "placement": "direct",
            "mass_value": 1e12, "mass_unit": "kg", "radius_value": 1.0,
            "radius_unit": "km", "albedo": 0.04, "spin_period_h": 8.0,
            "spin_phase_deg": 0.0, "spin_axis": [0, 0, 1],
            "x_au": 2.0, "y_au": 0.0, "z_au": 0.0, "speed_km_s": 20.0,
            "speed_azimuth_deg": 90.0, "speed_elevation_deg": 0.0,
            "atmosphere": atmosphere})
    assert error.value.status == 400

    system = isolated_world()
    system.bodies["C"].extra["atmosphere"] = atmosphere
    with pytest.raises(ValueError, match="cannot have"):
        world_mod.system_to_dict(system)
    raw = world_mod.system_to_dict(isolated_world())
    next(b for b in raw["bodies"] if b["kind"] == COMET)["extra"] = {
        "atmosphere": atmosphere}
    with pytest.raises(ValueError, match="cannot have"):
        world_mod.dict_to_system(raw)


def test_comet_cannot_host_observation_points(comet_app):
    app = comet_app
    point = {"name": "bad", "body": "C", "latitude_deg": 0.0,
             "longitude_deg": 0.0, "confirm": True}
    with pytest.raises(app.HttpError) as error:
        app.api_save_observation(point)
    assert error.value.status == 400
    system = isolated_world()
    system.observation_points.append(dict(point))
    with pytest.raises(ValueError, match="not comets"):
        world_mod.system_to_dict(system)
    raw = world_mod.system_to_dict(isolated_world())
    raw["observations"].append({k: point[k] for k in
                                ("name", "body", "latitude_deg", "longitude_deg")})
    with pytest.raises(ValueError, match="not comets"):
        world_mod.dict_to_system(raw)
