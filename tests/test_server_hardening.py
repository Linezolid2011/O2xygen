"""Regression tests for the 2026-12 server API hardening pass.

All probes use in-memory fakes or pytest's temporary directories. No web listener
is started and no repository world archive is modified.
"""
import io
import math
import sys
import threading
from contextlib import contextmanager
from email.message import Message
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "server"))

import app
import evolution
from evolution import EvolutionJob
from o2xygen.constants import AU, DAY, G, M_EARTH, M_SUN, R_EARTH_MEAN
from o2xygen.system import BODY, STAR, Body, System
from o2xygen import world as world_mod
from workspace import Workspace


def _world(with_mist_inputs=False):
    system = System("Hardening")
    extra = ({"mini_msun": 1.0, "feh": 0.0, "age0_gyr": 1.0}
             if with_mist_inputs else {})
    system.add(Body("S", STAR, mass_kg=M_SUN, luminosity_w=3.828e26,
                    extra=extra))
    system.add(Body("P", BODY, mass_kg=M_EARTH, radius_m=R_EARTH_MEAN,
                    pos0=[AU, 0.0, 0.0],
                    vel0=[0.0, math.sqrt(G * M_SUN / AU), 0.0], albedo=0.2))
    return system


@pytest.fixture
def isolated_app(tmp_path, monkeypatch):
    system = _world(with_mist_inputs=True)
    workspace = Workspace(system, grid_getter=None)
    monkeypatch.setattr(app, "SYSTEM", system)
    monkeypatch.setattr(app, "WS", workspace)
    monkeypatch.setattr(app, "CURRENT_WORLD", "Hardening")
    monkeypatch.setattr(app, "WORLDS_DIR", tmp_path)
    monkeypatch.setitem(app._EVOLUTION, "job", None)
    return app


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_shared_float_coercers_reject_nonfinite(value):
    with pytest.raises(app.HttpError) as body_error:
        app._body_float({"x": value}, "x")
    with pytest.raises(app.HttpError) as query_error:
        app._query_float({"x": [value]}, "x")
    assert body_error.value.status == query_error.value.status == 400


def test_structure_and_temperature_domain_errors_are_400(isolated_app, monkeypatch):
    for body in ({"mass_earth": 1.0, "rotation_h": 0.0},
                 {"mass_earth": 1.0, "rotation_h": -1.0}):
        with pytest.raises(app.HttpError) as error:
            isolated_app.api_structure("P", body)
        assert error.value.status == 400

    called = False
    def unexpected_integration(*_args):
        nonlocal called
        called = True
        raise AssertionError("invalid request reached the integrator")
    monkeypatch.setattr(isolated_app.WS, "flux_series_forward", unexpected_integration)
    for body in ({"albedo": 2.0}, {"albedo": float("nan")},
                 {"regime": "unknown"}, {"span_days": -1.0}, {"n": "nan"}):
        with pytest.raises(app.HttpError) as error:
            isolated_app.api_temperature("P", body)
        assert error.value.status == 400
    assert called is False


def test_forward_state_and_temperature_preflight_integration_budget(isolated_app,
                                                                      monkeypatch):
    monkeypatch.setattr(app, "MAX_INTEGRATE_STEPS", 10)
    monkeypatch.setattr(isolated_app.WS, "state_at",
                        lambda *_args: pytest.fail("over-budget state reached Workspace"))
    monkeypatch.setattr(isolated_app.WS, "flux_series_forward",
                        lambda *_args: pytest.fail("over-budget series reached Workspace"))
    with pytest.raises(app.HttpError) as state_error:
        isolated_app.api_get_state({"t_days": ["100"]})
    with pytest.raises(app.HttpError) as temperature_error:
        isolated_app.api_temperature("P", {"span_days": 100.0})
    assert state_error.value.status == temperature_error.value.status == 413


def test_concurrent_evolution_start_has_one_winner(isolated_app, monkeypatch):
    created = []
    class FakeJob:
        def __init__(self, *_args):
            self.state = "running"
            created.append(self)
        @property
        def active(self):
            return self.state in ("running", "paused")
        def start(self):
            pass
        def status(self):
            return {"state": self.state}

    monkeypatch.setattr(app, "EvolutionJob", FakeJob)
    monkeypatch.setattr(app, "_world_path", lambda _name: Path("unused.oxygen"))
    start_barrier = threading.Barrier(2)
    outcomes = []
    def start():
        try:
            start_barrier.wait(timeout=5)
            outcomes.append(app.api_evolve_start({
                "duration_days": 1.0, "speed_days_per_s": 1.0}))
        except app.HttpError as error:
            outcomes.append(error)

    threads = [threading.Thread(target=start) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)
    assert all(not thread.is_alive() for thread in threads)
    assert len(created) == 1
    assert sum(isinstance(item, dict) for item in outcomes) == 1
    conflict = next(item for item in outcomes if isinstance(item, app.HttpError))
    assert conflict.status == 409


def test_pause_speed_resume_use_read_lease_but_remain_mutations(isolated_app,
                                                                  monkeypatch):
    class FakeJob:
        def __init__(self):
            self.state = "paused"
        @property
        def active(self):
            return True
        def pause(self):
            self.state = "paused"
        def resume(self):
            self.state = "running"
        def set_speed(self, _speed):
            pass
        def status(self):
            return {"state": self.state}

    monkeypatch.setitem(app._EVOLUTION, "job", FakeJob())
    leases = []
    original_read, original_write = app._STATE_GATE.read, app._STATE_GATE.write
    @contextmanager
    def record_read():
        leases.append("read")
        with original_read():
            yield
    @contextmanager
    def record_write():
        leases.append("write")
        with original_write():
            yield
    monkeypatch.setattr(app._STATE_GATE, "read", record_read)
    monkeypatch.setattr(app._STATE_GATE, "write", record_write)

    app.route_api("POST", ["api", "evolve", "pause"], {}, {})
    app.route_api("POST", ["api", "evolve", "speed"], {},
                  {"speed_days_per_s": 2.0})
    app.route_api("POST", ["api", "evolve", "resume"], {}, {})
    assert leases == ["read", "read", "read"]
    # Security still treats these as mutations even though they need no write
    # lease: cross-origin pause/speed/resume requests remain forbidden.
    for operation in ("pause", "speed", "resume"):
        assert not app._read_only_post(["evolve", operation])


def test_star_edit_validation_failure_does_not_mutate_live_inputs(isolated_app,
                                                                   monkeypatch):
    monkeypatch.setattr(app, "_grid_getter", lambda: None)
    before = dict(isolated_app.SYSTEM.bodies["S"].extra)
    with pytest.raises(app.HttpError) as error:
        isolated_app.api_star_edit({"name": "S", "mini_msun": 2.0,
                                    "age0_gyr": 3.0})
    assert error.value.status == 503
    assert isolated_app.SYSTEM.bodies["S"].extra == before


def test_add_body_save_failure_restores_catalog_and_simulation(isolated_app,
                                                                monkeypatch):
    def fail_save(*_args):
        raise OSError("simulated disk full")
    monkeypatch.setattr(world_mod, "save_world", fail_save)
    with pytest.raises(OSError, match="disk full"):
        isolated_app.api_add_body({
            "name": "Ghost", "kind": "body", "placement": "direct",
            "mass_value": 1.0, "radius_value": 1.0, "confirm": True})
    assert "Ghost" not in isolated_app.SYSTEM.bodies
    assert "Ghost" not in isolated_app.WS.sim._index
    assert set(isolated_app.SYSTEM.bodies) == {"S", "P"}


def test_observation_save_failure_restores_live_points(isolated_app, monkeypatch):
    monkeypatch.setattr(world_mod, "save_world",
                        lambda *_args: (_ for _ in ()).throw(OSError("disk full")))
    with pytest.raises(OSError, match="disk full"):
        isolated_app.api_save_observation({
            "name": "LostPoint", "body": "P", "latitude_deg": 0.0,
            "longitude_deg": 0.0, "confirm": True})
    assert isolated_app.SYSTEM.observation_points == []
    assert isolated_app.WS.system.observation_points == []


@pytest.mark.parametrize("duration,speed", [
    (float("nan"), 1.0), (float("inf"), 1.0), (1.0, float("inf")),
    (1.0, float("nan")), (0.0, 1.0), (1.0, -2.0),
])
def test_evolution_job_rejects_invalid_clock_parameters(isolated_app, duration, speed):
    with pytest.raises(ValueError):
        EvolutionJob(isolated_app.WS, Path("unused"), duration, speed, False)


def test_evolution_pacing_uses_monotonic_not_wall_clock(isolated_app, monkeypatch):
    class FakeSim:
        def __init__(self):
            self.t = 0.0
            self.dt_s = DAY
            self.job = None
        @property
        def t_s(self):
            return self.t
        def integrate_to(self, target, record_checkpoints=False):
            self.t = target
            self.job.state = "cancelled"
    class FakeWS:
        def __init__(self):
            self.sim = FakeSim()
            self.lock = threading.RLock()
        def _evolve_between(self, _start, stop, record=False):
            self.sim.t = stop

    workspace = FakeWS()
    job = EvolutionJob(workspace, Path("unused"), 200000.0, 1.0, False)
    workspace.sim.job = job
    monotonic_values = iter([0.0, 0.0, 10.0, 10.0])
    monkeypatch.setattr(evolution.time, "monotonic", lambda: next(monotonic_values))
    monkeypatch.setattr(evolution.time, "time",
                        lambda: pytest.fail("pacing consulted the mutable wall clock"))
    monkeypatch.setattr(evolution.time, "sleep", lambda _seconds: None)
    job._run()
    assert job.done_days == pytest.approx(10.0)
    assert job.error is None


def _json_handler(raw=b"", content_length=None, transfer_encoding=None):
    headers = Message()
    if content_length is not None:
        headers["Content-Length"] = str(content_length)
    if transfer_encoding is not None:
        headers["Transfer-Encoding"] = transfer_encoding
    return SimpleNamespace(headers=headers, rfile=io.BytesIO(raw),
                           MAX_JSON_BODY_BYTES=app.Handler.MAX_JSON_BODY_BYTES)


def test_json_body_limits_and_framing_errors():
    with pytest.raises(app.HttpError) as invalid:
        app.Handler._read_json_body(_json_handler(content_length="not-a-number"))
    with pytest.raises(app.HttpError) as oversized:
        app.Handler._read_json_body(_json_handler(
            content_length=app.Handler.MAX_JSON_BODY_BYTES + 1))
    with pytest.raises(app.HttpError) as truncated:
        app.Handler._read_json_body(_json_handler(b"{}", content_length=3))
    with pytest.raises(app.HttpError) as chunked:
        app.Handler._read_json_body(_json_handler(
            b"{}", content_length=2, transfer_encoding="chunked"))
    assert invalid.value.status == truncated.value.status == chunked.value.status == 400
    assert oversized.value.status == 413
    assert app.Handler._read_json_body(_json_handler(b'{"ok":true}', 11)) == {"ok": True}


def test_json_response_rejects_nonfinite_numbers():
    handler = SimpleNamespace(_send_bytes=lambda *_args: None)
    with pytest.raises(ValueError):
        app.Handler._send_json(handler, {"bad": float("nan")})
    with pytest.raises(ValueError):
        app._sse_frame("pose", {"bad": float("inf")})


def _pose_workspace(name, x, generation):
    particle = SimpleNamespace(x=x, y=0.0, z=0.0)
    sim = SimpleNamespace(t_s=0.0, sim=SimpleNamespace(particles=[particle]),
                          _index={name: 0})
    return SimpleNamespace(lock=threading.RLock(), sim=sim,
                           _generation=generation)


def test_sse_reanchors_same_timestamp_generation_change(monkeypatch):
    old = _pose_workspace("OLD", 1.0, 4)
    new = _pose_workspace("NEW", 2.0, 5)
    class Sink:
        def __init__(self):
            self.frames = []
            self.flushes = 0
        def write(self, data):
            self.frames.append(data)
            app.WS = new
        def flush(self):
            self.flushes += 1
            if self.flushes >= 2:
                raise BrokenPipeError()

    sink = Sink()
    monkeypatch.setattr(app, "WS", old)
    monkeypatch.setattr(app.time, "sleep", lambda _seconds: None)
    app._sse_loop(SimpleNamespace(wfile=sink))
    assert len(sink.frames) == 2
    assert b"OLD" in sink.frames[0] and b"NEW" not in sink.frames[0]
    assert b"NEW" in sink.frames[1] and b'"generation":5' in sink.frames[1]


def test_grid_getter_starts_only_one_loader(monkeypatch):
    real_thread = threading.Thread
    ready = threading.Event()
    starts = []
    class FakeThread:
        def __init__(self, *_args, **_kwargs):
            pass
        def start(self):
            starts.append(1)

    monkeypatch.setattr(app, "_GRID", {"grid": None, "loading": False, "error": None})
    workers = [real_thread(target=lambda: (ready.wait(), app._grid_getter()))
               for _ in range(16)]
    for worker in workers:
        worker.start()
    monkeypatch.setattr(app.threading, "Thread", FakeThread)
    ready.set()
    for worker in workers:
        worker.join(timeout=10)
    assert all(not worker.is_alive() for worker in workers)
    assert len(starts) == 1


def test_grid_error_is_not_misreported_as_loading(monkeypatch):
    monkeypatch.setattr(app, "_GRID", {
        "grid": None, "loading": False, "error": "transient failure",
        "n_tracks": 0, "wd_grid": None, "wd_error": None, "n_wd_tracks": 0,
        "cool_grid": None, "cool_error": None, "n_cool_sequences": 0})
    payload, status = app.api_star_estimate({})
    assert status == 503
    assert payload == {"ready": False, "loading": False,
                       "error": "transient failure"}


def test_unroutable_body_names_are_rejected_at_preview(isolated_app):
    for name in ("A/B", "x" * 121):
        with pytest.raises(app.HttpError) as error:
            isolated_app.api_add_body_preview({
                "name": name, "kind": "body", "placement": "direct",
                "mass_value": 1.0, "radius_value": 1.0})
        assert error.value.status == 400


def test_loopback_host_and_browser_origin_policy():
    for host in ("127.0.0.1:8501", "localhost:8501", "[::1]:8501", None):
        assert app.Handler._valid_host_header(host)
    for host in ("example.com", "127.0.0.1.example.com", "user@127.0.0.1",
                 "localhost:bad", "localhost:0"):
        assert not app.Handler._valid_host_header(host)
    assert app.Handler._same_origin("http://localhost:8501", "localhost:8501")
    assert not app.Handler._same_origin("https://localhost:8501", "localhost:8501")
    assert not app.Handler._same_origin("http://example.com", "localhost:8501")
    assert not app.Handler._same_origin("null", "localhost:8501")

    def handler(origin=None):
        headers = Message()
        headers["Host"] = "localhost:8501"
        if origin is not None:
            headers["Origin"] = origin
        return SimpleNamespace(
            headers=headers, close_connection=False,
            _valid_host_header=app.Handler._valid_host_header,
            _same_origin=app.Handler._same_origin)

    # Non-browser clients without Origin and ordinary same-origin UI mutations
    # continue to work. Cross-origin mutations are rejected before any handler.
    app.Handler._check_request_security(handler(), "POST", ["api", "world", "save"])
    app.Handler._check_request_security(
        handler("http://localhost:8501"), "POST", ["api", "world", "save"])
    with pytest.raises(app.HttpError) as error:
        app.Handler._check_request_security(
            handler("http://example.com"), "POST", ["api", "world", "save"])
    assert error.value.status == 403
    duplicate_host = handler()
    duplicate_host.headers["Host"] = "127.0.0.1:8501"
    with pytest.raises(app.HttpError) as host_error:
        app.Handler._check_request_security(
            duplicate_host, "POST", ["api", "world", "save"])
    assert host_error.value.status == 403
    # Read-only calculations do not need a browser Origin header.
    app.Handler._check_request_security(
        handler("http://example.com"), "POST",
        ["api", "body", "P", "temperature"])
