"""Edit-mode body deletion: explicit confirmation, cascade and epoch rebuild."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "server"))

from o2xygen.constants import M_EARTH, M_SUN, R_EARTH_MEAN
from o2xygen.system import System, Body, STAR, BODY
from o2xygen import world as world_mod


@pytest.fixture
def delete_env(tmp_path, monkeypatch):
    import app
    monkeypatch.setattr(app, "WORLDS_DIR", tmp_path)
    monkeypatch.setattr(app, "_grid_getter", lambda: None)
    for key in ("SYSTEM", "WS", "CURRENT_WORLD"):
        monkeypatch.setattr(app, key, getattr(app, key))
    world = System("DeleteTest", origin="Moon")
    world.add(Body("Sun", STAR, mass_kg=M_SUN,
                   pos0=[0, 0, 0], vel0=[1, 2, 3]))
    world.add(Body("Moon", BODY, mass_kg=M_EARTH, radius_m=R_EARTH_MEAN,
                   pos0=[1e11, 2e10, 0], vel0=[10, 20, 30]))
    world.add(Body("Other", BODY, mass_kg=2 * M_EARTH, radius_m=R_EARTH_MEAN,
                   pos0=[-2e11, 3e10, 4e9], vel0=[-5, 6, 7]))
    world.observation_points = [
        {"name": "M1", "body": "Moon", "latitude_deg": 0, "longitude_deg": 0},
        {"name": "M2", "body": "Moon", "latitude_deg": 10, "longitude_deg": 20},
        {"name": "O1", "body": "Other", "latitude_deg": 30, "longitude_deg": 40},
    ]
    world.wind.mass_kg = 123.0
    world.wind.momentum_kg_m_s = np.array([1.0, 2.0, 3.0])
    world_mod.save_world(world, app._world_path("DeleteTest"))
    app._rebuild(world, "DeleteTest")
    return app


def test_delete_requires_confirmation_existing_body_and_idle(delete_env):
    app = delete_env
    with pytest.raises(app.HttpError) as exc:
        app.api_body_delete({"name": "Moon"})
    assert exc.value.status == 400
    with pytest.raises(app.HttpError) as exc:
        app.api_body_delete({"name": "Missing", "confirm": True})
    assert exc.value.status == 404
    app._EVOLUTION["job"] = type("Active", (), {"state": "running", "active": True})()
    try:
        with pytest.raises(app.HttpError) as exc:
            app.api_body_delete({"name": "Moon", "confirm": True})
        assert exc.value.status == 409
    finally:
        app._EVOLUTION["job"] = None


def test_delete_cascades_points_and_preserves_remaining_absolute_state(delete_env):
    app = delete_env
    before = app.WS.sim.live_state()
    response = app.route_api("POST", ["api", "body", "Moon", "delete"], {},
                             {"name": "Moon", "confirm": True})[0]
    assert response["ok"] and response["remaining_bodies"] == 2
    assert response["removed_observations"] == ["M1", "M2"]
    assert list(app.SYSTEM.bodies) == ["Sun", "Other"]
    assert [p["name"] for p in app.SYSTEM.observation_points] == ["O1"]
    assert app.SYSTEM.origin is None
    assert app.WS.sim.wind.mass_kg == 0.0
    for name in ("Sun", "Other"):
        p, v = app.WS.sim.live_state()[name]
        assert np.allclose(p, before[name][0], rtol=0, atol=1e-6)
        assert np.allclose(v, before[name][1], rtol=0, atol=1e-9)
    saved = world_mod.load_world(app._world_path("DeleteTest"))
    assert "Moon" not in saved.bodies
    assert [p["name"] for p in saved.observation_points] == ["O1"]


def test_delete_star_and_then_last_body_yields_empty_world(delete_env):
    app = delete_env
    assert app.api_body_delete({"name": "Sun", "confirm": True})["remaining_bodies"] == 2
    assert "Sun" not in app.SYSTEM.bodies
    assert app.api_body_delete({"name": "Moon", "confirm": True})["remaining_bodies"] == 1
    result = app.api_body_delete({"name": "Other", "confirm": True})
    assert result["remaining_bodies"] == 0
    assert app.api_get_system()["bodies"] == []
    assert app.api_get_state({})["bodies"] == {}
    saved = world_mod.load_world(app._world_path("DeleteTest"))
    assert saved.bodies == {} and saved.observation_points == []
