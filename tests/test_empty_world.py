"""Empty archives are valid worlds: open, initialize, query and save them."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "server"))

from o2xygen import world as world_mod
from o2xygen.system import System
from workspace import Workspace


def test_blank_archive_loads_as_empty_world(tmp_path):
    path = tmp_path / "Blank.oxygen"
    path.write_text("", encoding="utf-8")
    system = world_mod.load_world(path)
    assert system.name == "Blank"
    assert system.bodies == {}


def test_empty_workspace_state_and_save_roundtrip(tmp_path):
    system = world_mod.dict_to_system({
        "format": "o2xygen-world", "version": 3, "name": "Empty", "bodies": [],
    })
    ws = Workspace(system, grid_getter=None)
    state = ws.state_at(None)
    assert state["bodies"] == {} and state["stars"] == {}
    assert state["conservation"]["bodies"]["mass_kg"] == 0.0
    assert state["conservation"]["bodies"]["barycenter_m"] is None
    assert state["conservation"]["total"]["barycenter_m"] is None
    ws.advance_to(1.0)
    assert ws.state_at(None)["t_days"] == pytest.approx(1.0)
    path = world_mod.save_world(ws.snapshot_for_save(), tmp_path / "Empty.oxygen")
    assert world_mod.load_world(path).bodies == {}


def test_blank_archive_is_materialized_on_open(tmp_path, monkeypatch):
    import app
    monkeypatch.setattr(app, "WORLDS_DIR", tmp_path)
    path = app._world_path("空白世界")
    path.parent.mkdir(parents=True)
    path.write_text("  \n", encoding="utf-8")
    system = app._load_system("空白世界")
    assert system.name == "空白世界" and system.bodies == {}
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["format"] == "o2xygen-world"
    assert saved["version"] == 3 and saved["bodies"] == []


def test_empty_world_load_api_and_initial_world_selection(tmp_path, monkeypatch):
    import app
    monkeypatch.setattr(app, "WORLDS_DIR", tmp_path)
    world_mod.save_world(System("Empty"), app._world_path("Empty"))
    assert app._initial_world_name() == "Empty"       # no hardcoded 白玫瑰
    monkeypatch.setattr(app, "_evolution_active", lambda: False)
    # api_world_load rebuilds app-global SYSTEM/WS/CURRENT_WORLD; register the
    # originals with monkeypatch so this acceptance test cannot leak a world
    # switch into later tests.
    for key in ("SYSTEM", "WS", "CURRENT_WORLD"):
        monkeypatch.setattr(app, key, getattr(app, key))
    assert app.api_world_load({"name": "Empty"}) == {"ok": True, "world": "Empty"}
    assert app.api_get_system()["bodies"] == []
    assert app.api_get_state({})["bodies"] == {}


def test_malformed_nonempty_archive_is_a_client_error(tmp_path, monkeypatch):
    import app
    monkeypatch.setattr(app, "WORLDS_DIR", tmp_path)
    path = app._world_path("Broken")
    path.parent.mkdir(parents=True)
    path.write_text("{not-json", encoding="utf-8")
    with pytest.raises(app.HttpError) as exc:
        app._load_system("Broken")
    assert exc.value.status == 400
