"""o2xygen WebUI backend — stdlib HTTP server over the o2xygen physics engine.

No web framework (ADR-0020): Python's http.server (ThreadingHTTPServer) is
sufficient — the API is a handful of JSON endpoints plus static hosting for
web/, and the workspace lock already serialises the physics.

Worlds are files (ADR-0016): [worldname].oxygen in WORLDS_DIR. Each world
is a flat N-body system with Cartesian initial conditions; time is seconds
since the world's time origin (displayed as yyyy-mm-dd From origin).

API contract (unchanged from the FastAPI era — the client depends on it):
  GET  /api/system                       world + engine + body catalog
  GET  /api/state[?t_days=]              snapshot (None = live clock)
  GET  /api/body/{name}[?t_days=]        irradiation + osculating elements
  POST /api/body/{name}/structure        mass-radius/gravity/layering
  POST /api/body/{name}/temperature      forward temperature table
  GET  /api/star/status | /api/star/ensure
  POST /api/star/estimate                MIST interpolation (503 while loading)
  POST /api/pipeline                     one-click solve
  POST /api/add_body                     (409 during evolution)
  POST /api/evolve/start|pause|resume|cancel|speed, GET /api/evolve/status
  GET  /api/debug/metrics
  GET  /api/worlds, POST /api/world/load|save|align
Errors are JSON {"detail": msg} with 400/404/409/413/503 as before.
"""
import json
import logging
import math
import mimetypes
import os
import socket
import sys
import threading
import time
import traceback
from contextlib import contextmanager
from functools import wraps
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import parse_qs, unquote, urlsplit

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "server"))

from o2xygen.constants import AU, DAY, L_SUN, M_EARTH, M_SUN, R_EARTH_MEAN, R_SUN, gm, G
from o2xygen.kepler import Elements, elements_to_state
from o2xygen.system import System, Body, STAR, BODY, COMET
from o2xygen.temperature import equilibrium_temperature
from o2xygen.nbody import IntegrateBudgetExceeded, MAX_INTEGRATE_STEPS
from o2xygen import mass_radius, structure as struct_mod
from o2xygen import world as world_mod
from o2xygen.astroframe import (normalize_astro_frame, position_radec,
                                world_to_icrs_pc, julian_year, quat_rotate)
from o2xygen.atmosphere import normalize_atmosphere, default_atmosphere, SphericalAtmosphere
from o2xygen.observation import normalize_point, validate_points, local_frame, enu_angles
from o2xygen.atmosphere_cache import optics_key, load_or_build_atmosphere, spectrum_rgb
from o2xygen.appearance import normalize_color_rgb

WEB_DIR = ROOT / "web"
DOCS_DIR = ROOT / "docs"
# User worlds are separate from reference data (.data).  Each world owns a
# directory so expensive derived resources can later live beside its save.
WORLDS_DIR = Path(os.environ.get("O2YGEN_WORLDS_DIR", ROOT / "data" / "worlds"))

VERSION = (DOCS_DIR / "version.txt").read_text(encoding="utf-8").strip()

log = logging.getLogger("o2xygen")


class HttpError(Exception):
    """Endpoint-level error -> JSON {"detail": ...} with an HTTP status."""

    def __init__(self, status: int, detail: str):
        super().__init__(detail)
        self.status = status
        self.detail = detail


# ------------------------------------------------------------- MIST grid -----
_GRID = {"grid": None, "loading": False, "error": None, "n_tracks": 0,
         "wd_grid": None, "wd_error": None, "n_wd_tracks": 0,
         "cool_grid": None, "cool_error": None, "n_cool_sequences": 0}
_GRID_LOCK = threading.Lock()


def _load_grid():
    try:
        import pickle
        from mist_data import ensure_extracted, grid_dirs
        from o2xygen.stars import MistGrid
        # bundled data lives inside the repo: .data/MIST-compact (chunked
        # volumes, in git) -> .data/MIST (extracted on first boot, cached)
        extracted = ensure_extracted(ROOT)
        dirs = {feh: d for feh, d in grid_dirs(extracted).items() if d.is_dir()}
        if not dirs:
            raise FileNotFoundError(f"no MIST grids under {extracted}")
        cache = extracted / "mist_grid_cache.pkl"
        src_mtime = max(d.stat().st_mtime for d in dirs.values())
        if cache.exists() and cache.stat().st_mtime > src_mtime:
            with open(cache, "rb") as f:
                candidate = pickle.load(f)
            if getattr(candidate, "cache_version", 0) >= 2:
                _GRID["grid"] = candidate
        if _GRID["grid"] is None:
            grid = MistGrid(dirs)
            with open(cache, "wb") as f:
                pickle.dump(grid, f, protocol=5)
            _GRID["grid"] = grid
        _GRID["n_tracks"] = sum(len(v[0]) for v in _GRID["grid"]._tracks.values())
        try:
            from o2xygen.wd_mist3 import Mist3WDGrid
            wd_path = ROOT / ".data" / "mist3_wd.npz"
            if not wd_path.exists():
                raise FileNotFoundError(f"no MIST III WD grid at {wd_path}")
            _GRID["wd_grid"] = Mist3WDGrid(wd_path)
            _GRID["n_wd_tracks"] = _GRID["wd_grid"].n_tracks
        except Exception as e:
            _GRID["wd_error"] = str(e)
            log.exception("MIST III WD grid load failed")
        try:
            from o2xygen.wdcool import WDCoolGrid
            cool_path = ROOT / ".data" / "wdcool.npz"
            if not cool_path.exists():
                raise FileNotFoundError(f"no WDCool grid at {cool_path}")
            _GRID["cool_grid"] = WDCoolGrid(cool_path)
            _GRID["n_cool_sequences"] = _GRID["cool_grid"].n_sequences
        except Exception as e:
            _GRID["cool_error"] = str(e)
            log.exception("WDCool grid load failed")
    except Exception as e:                       # pragma: no cover
        _GRID["error"] = str(e)
        log.exception("MIST grid load failed")
    finally:
        # without this, /api/star/status reported "loading" forever after
        # the first attempt (success OR failure), and no retry could start
        _GRID["loading"] = False


def _grid_getter():
    # The check-and-start is one transaction: concurrent first contacts must not
    # extract the same tracks and overwrite the same pickle cache in parallel.
    with _GRID_LOCK:
        if _GRID["grid"] is None and not _GRID["loading"] and _GRID["error"] is None:
            _GRID["loading"] = True
            threading.Thread(target=_load_grid, daemon=True).start()
        return _GRID["grid"]


def _evaluate_stellar(mini_msun: float, feh: float, age_yr: float,
                      body=None):
    """Unified lifecycle; WDCool only for WD mass outside MIST III."""
    from o2xygen.lifecycle import evaluate_stellar
    return evaluate_stellar(mini_msun, feh, age_yr,
                            _grid_getter(), _GRID["wd_grid"],
                            _GRID["cool_grid"], body.extra if body else None)


# ------------------------------------------------------------- workspace -----
from workspace import Workspace          # noqa: E402


class _StateGate:
    """Reader/writer gate for the legacy SYSTEM/WS/CURRENT_WORLD globals.

    API readers hold a shared read lease, so expensive private-copy queries can
    overlap without observing a half-published world switch. Writers are
    exclusive and reentrant; waiting writers prevent read-side starvation.
    """

    def __init__(self):
        self._condition = threading.Condition(threading.Lock())
        self._readers = 0
        self._waiting_writers = 0
        self._writer_thread = None
        self._writer_depth = 0

    @contextmanager
    def read(self):
        ident = threading.get_ident()
        with self._condition:
            nested_writer = self._writer_thread == ident
            if not nested_writer:
                while self._writer_thread is not None or self._waiting_writers:
                    self._condition.wait()
                self._readers += 1
        if nested_writer:
            yield
            return
        try:
            yield
        finally:
            with self._condition:
                self._readers -= 1
                if self._readers == 0:
                    self._condition.notify_all()

    @contextmanager
    def write(self):
        ident = threading.get_ident()
        with self._condition:
            nested = self._writer_thread == ident
            if nested:
                self._writer_depth += 1
            else:
                self._waiting_writers += 1
                try:
                    while self._writer_thread is not None or self._readers:
                        self._condition.wait()
                finally:
                    self._waiting_writers -= 1
                self._writer_thread = ident
                self._writer_depth = 1
        try:
            yield
        finally:
            with self._condition:
                self._writer_depth -= 1
                if not nested:
                    self._writer_thread = None
                    self._condition.notify_all()


_STATE_GATE = _StateGate()


def _state_write(function):
    """Serialize a direct API mutation with HTTP world/evolution transitions."""
    @wraps(function)
    def guarded(*args, **kwargs):
        with _STATE_GATE.write():
            return function(*args, **kwargs)
    return guarded


def _worlds_dir() -> Path:
    WORLDS_DIR.mkdir(parents=True, exist_ok=True)
    return WORLDS_DIR


def _check_world_name(name: str) -> str:
    """World names become file names — refuse anything that could escape
    WORLDS_DIR or corrupt the .oxygen suffix mapping (path separators,
    drive letters, dots, '.'-only names)."""
    name = (name or "").strip()
    if not name:
        raise HttpError(400, "empty world name")
    if name in (".", "..") or any(c in name for c in '/\\:.'):
        raise HttpError(400, f"illegal world name {name!r}")
    return name


def _world_path(name: str) -> Path:
    """The sole save path for a world: data/worlds/name/name.oxygen."""
    name = _check_world_name(name)
    return _worlds_dir() / name / f"{name}.oxygen"


def _world_names() -> list[str]:
    """World directories with an exactly matching .oxygen file inside."""
    return sorted(p.name for p in _worlds_dir().iterdir()
                  if p.is_dir() and (p / f"{p.name}.oxygen").is_file())


def _bootstrap_worlds():
    """First run: materialise the built-in 白玫瑰 world as a real file."""
    if not _world_names():
        from preset import build_preset
        world_mod.save_world(build_preset(), _world_path("白玫瑰"))


def _load_system(name: str) -> System:
    path = _world_path(name)
    if not path.exists():
        raise HttpError(404, f"no world '{name}'")
    try:
        system = world_mod.load_world(path)
    except ValueError as e:
        raise HttpError(400, f"世界存档 '{name}' 无效: {e}") from e
    if not path.read_text(encoding="utf-8-sig").strip():
        # Opening a blank archive initializes it to a real schema-v4 save.
        world_mod.save_world(system, path)
    return system


def _initial_world_name() -> str:
    names = _world_names()
    return "白玫瑰" if "白玫瑰" in names else names[0]


_bootstrap_worlds()
INITIAL_WORLD = _initial_world_name()
SYSTEM = _load_system(INITIAL_WORLD)
WS = Workspace(SYSTEM, grid_getter=_grid_getter,
               wd_grid_getter=lambda: _GRID["wd_grid"],
               cool_grid_getter=lambda: _GRID["cool_grid"])
WS._generation = 0
CURRENT_WORLD = INITIAL_WORLD


def _rebuild(system: System, name: str) -> None:
    global SYSTEM, WS, CURRENT_WORLD
    with _STATE_GATE.write():
        generation = getattr(WS, "_generation", 0) + 1
        replacement = Workspace(system, grid_getter=_grid_getter,
                                wd_grid_getter=lambda: _GRID["wd_grid"],
                                cool_grid_getter=lambda: _GRID["cool_grid"])
        replacement._generation = generation
        # HTTP readers hold the gate for their whole dispatch. These three
        # assignments therefore become one externally visible publication.
        SYSTEM = system
        WS = replacement
        CURRENT_WORLD = name


def _mark_pose_changed(ws=None):
    """Invalidate SSE pose history even when the simulation clock is unchanged."""
    ws = WS if ws is None else ws
    with ws.lock:
        ws._generation = getattr(ws, "_generation", 0) + 1


def _rollback_workspace(snapshot: System, name: str):
    try:
        _rebuild(snapshot, name)
    except Exception:
        log.error("workspace rollback failed\n%s", traceback.format_exc())


def body_json(b: Body, properties_ready: bool = True) -> dict:
    d = {
        "name": b.name, "kind": b.kind,
        "kind_label": ("恒星" if b.kind == STAR else
                       "彗星" if b.kind == COMET else "天体"),
        "mass_kg": b.mass_kg, "radius_m": b.radius_m,
        "albedo": b.albedo,
        "rotation_period_s": b.rotation_period_s,
        "spin_axis": [float(x) for x in b.spin_axis],
        "spin_rate_rad_s": float(b.spin_rate_rad_s),
        "spin_phase_rad": float(b.spin_phase_rad),
        "luminosity_w": b.luminosity_w,
        "extra": b.extra,
        "properties_ready": bool(properties_ready),
    }
    if b.kind == COMET and b.name in WS.sim._index:
        # Comet mass is dynamical output; the catalog still holds its epoch
        # input and must not resurrect lost volatiles in UI or autosaves.
        d["mass_kg"] = float(WS.sim.sim.particles[WS.sim._index[b.name]].m)
    if b.kind == STAR and not properties_ready:
        # A MIST seed is not the current stellar mass, and an unloaded radius
        # is zero. Expose neither as a physical output during staged startup.
        d["mass_kg"] = None
        d["radius_m"] = None
        d["luminosity_w"] = None
        d["extra"] = {k: v for k, v in b.extra.items() if k != "teff_k"}
    return d


# ------------------------------------------------------------- evolution ----
from evolution import EvolutionJob          # noqa: E402

_EVOLUTION: dict = {"job": None}


def _evolution_active() -> bool:
    j = _EVOLUTION["job"]
    return j is not None and j.active


def _job_or_404() -> EvolutionJob:
    j = _EVOLUTION["job"]
    if j is None or not j.active:
        raise HttpError(404, "no active evolution")
    return j


# --------------------------------------------------------- request helpers ---
def _body_float(body: dict, key: str, default=None, required: bool = False) -> float:
    """float coercion for a JSON field (pydantic's old role, minus the magic)."""
    v = body.get(key, None)
    if v is None:
        if required:
            raise HttpError(400, f"missing required field '{key}'")
        return default
    try:
        value = float(v)
    except (TypeError, ValueError, OverflowError):
        raise HttpError(400, f"field '{key}' must be a number")
    if not math.isfinite(value):
        raise HttpError(400, f"field '{key}' must be finite")
    return value


def _body_str(body: dict, key: str, default=None, required: bool = False) -> str:
    v = body.get(key, None)
    if v is None:
        if required:
            raise HttpError(400, f"missing required field '{key}'")
        return default
    if not isinstance(v, str):
        raise HttpError(400, f"field '{key}' must be a string")
    return v


def _query_float(query: dict, key: str) -> float | None:
    v = query.get(key)
    if not v:
        return None
    try:
        value = float(v[0])
    except (TypeError, ValueError, OverflowError):
        raise HttpError(400, f"query parameter '{key}' must be a number")
    if not math.isfinite(value):
        raise HttpError(400, f"query parameter '{key}' must be finite")
    return value


def _require_integration_budget(span_days: float, description: str) -> None:
    """Preflight raw-copy work that Workspace cannot bound on our behalf."""
    steps = abs(span_days) * DAY / WS.sim.dt_s
    if not math.isfinite(steps) or steps + 1 > MAX_INTEGRATE_STEPS:
        raise HttpError(
            413, f"{description} needs ~{steps:.3g} steps > budget "
            f"{MAX_INTEGRATE_STEPS} (dt={WS.sim.dt_s/DAY:.3g} d)")


def _state_query_time(query: dict) -> float | None:
    t_days = _query_float(query, "t_days")
    if t_days is not None:
        with WS.lock:
            future_days = t_days - WS.sim.t_s / DAY
            if future_days > 0:
                _require_integration_budget(future_days, "forward state query")
    return t_days


# ------------------------------------------------------------------ API ------
def api_get_system():
    props = WS._star_props_at(WS.sim.t_s)
    return {"name": SYSTEM.name, "world": CURRENT_WORLD,
            "origin": SYSTEM.origin,
            "version": VERSION,
            "engine": {"integrator": WS.sim.integrator, "dt_s": WS.sim.dt_s},
            "bodies": [body_json(b, properties_ready=b.kind != STAR or b.name in props)
                       for b in SYSTEM.bodies.values()],
            "observations": [dict(p) for p in SYSTEM.observation_points]}


def api_get_state(query):
    """Live N-body state. NON-DESTRUCTIVE (ADR-0018): t_days=None -> current
    sim time; any explicit t_days is answered from a checkpoint-restored copy
    and never moves the shared clock."""
    try:
        return WS.state_at(_state_query_time(query))
    except IntegrateBudgetExceeded as e:
        raise HttpError(413, str(e))


def api_get_body(name, query):
    b = SYSTEM.bodies.get(name)
    if b is None:
        raise HttpError(404, f"no body '{name}'")
    try:
        got = WS.flux_at(name, _state_query_time(query))
    except IntegrateBudgetExceeded as e:
        raise HttpError(413, str(e))
    ill = got["illumination"]
    osc = got["snapshot"]["elements"].get(name)
    flux = ill["total"]
    T_eq = equilibrium_temperature(flux, albedo=b.albedo, regime="dayside")
    cool_input = None
    try:
        mini = b.extra.get("mini_msun", b.mass_kg / M_SUN)
        feh = b.extra.get("feh", 0.0)
        final = _GRID["grid"].final_point(mini, feh)
        covered = _GRID["wd_grid"].wd_mass_covered(final["mass_msun"], feh)
        formation = final["age_yr"]
        age_yr = b.extra.get("age0_gyr", 1.0) * 1e9 + WS.sim.t_s / (365.25 * DAY)
        cool_input = {"mass_msun": final["mass_msun"],
                      "formation_age_gyr": formation / 1e9,
                      "covered_by_mist3": covered,
                      "active": age_yr >= formation and not covered}
    except Exception:
        cool_input = None
    props = WS._star_props_at(WS.sim.t_s)
    return {
        "body": body_json(b, properties_ready=b.kind != STAR or b.name in props),
        "illumination": ill,
        "flux_wm2": flux,
        "t_eq_k": T_eq,
        "period_days": None if osc is None else osc["period_days"],
        "osculating": osc,
        "wdcool_input": cool_input,
        "comet": got["snapshot"].get("comets", {}).get(name),
    }


def api_structure(name, body):
    b = SYSTEM.bodies.get(name)
    if b is None:
        raise HttpError(404, f"no body '{name}'")
    mass_earth = _body_float(body, "mass_earth")
    cmf = _body_float(body, "cmf", 0.3)
    model = _body_str(body, "model", "prem")
    rotation_h = _body_float(body, "rotation_h", 24.0)
    m_earth = mass_earth if mass_earth else b.mass_kg / M_EARTH
    if model not in ("prem", "zeng2019"):
        raise HttpError(400, f"unknown structure model {model!r}")
    if rotation_h <= 0.0:
        raise HttpError(400, "rotation_h must be positive")
    model_used = model
    try:
        r_earth = mass_radius.radius_earth_r(m_earth, cmf, model=model)
    except ValueError:
        # small bodies (moons) sit below the PREM fit window but inside the
        # wider Zeng(2019)-class window - serve them with the extended model
        # instead of erroring out of the one-click pipeline
        if model == "zeng2019":
            raise
        model_used = "zeng2019"
        try:
            r_earth = mass_radius.radius_earth_r(m_earth, cmf, model=model_used)
        except ValueError as e:
            raise HttpError(400, str(e))
    r_m = r_earth * R_EARTH_MEAN
    m_kg = m_earth * M_EARTH
    rho = m_kg / (4 / 3 * np.pi * r_m**3)
    omega = 2 * np.pi / (rotation_h * 3600.0)
    if not math.isfinite(omega):
        raise HttpError(400, "rotation_h produces a non-finite spin rate")
    mu = gm(m_kg)
    f_slow = struct_mod.flattening_slow_rotation(mu, r_m, omega)
    g_eq, g_pole = struct_mod.gravity_pair(mu, r_m, omega)
    layers = struct_mod.layered_density_table(m_kg, r_m, n_layers=4)
    return {
        "radius_earth_r": r_earth, "radius_m": r_m,
        "mean_density_g_cm3": rho / 1000.0,
        "flattening_slow": f_slow,
        "g_equator": g_eq, "g_pole": g_pole,
        "layers": [{"layer": l["layer"],
                    "r0": l["radius_range_frac"][0],
                    "r1": l["radius_range_frac"][1],
                    "rho_g_cm3": l["mean_density_kg_m3"] / 1000.0}
                   for l in layers],
        "model": model_used,
    }


def api_temperature(name, body):
    """Temperature table sampled ALONG the integration path (ADR-0015), on a
    restored copy - never moves the live clock (2026-11-15 desync incident).
    One dense pass serves both the chart and the table."""
    b = SYSTEM.bodies.get(name)
    if b is None:
        raise HttpError(404, f"no body '{name}'")
    albedo = _body_float(body, "albedo", 0.09)
    regime = _body_str(body, "regime", "dayside")
    span_days = _body_float(body, "span_days", 3652.5)
    n_req = _body_float(body, "n", 13)
    if not 0.0 <= albedo <= 1.0:
        raise HttpError(400, "albedo must be within 0..1")
    if regime not in ("dayside", "fast_rotator", "substellar"):
        raise HttpError(400, f"unknown temperature regime {regime!r}")
    if span_days < 0.0:
        raise HttpError(400, "span_days must be nonnegative")
    _require_integration_budget(span_days, "temperature series")

    dense_raw = WS.flux_series_forward(name, span_days, 400)
    def to_row(r):
        return {"d": r["d"], "flux": r["flux"],
                "T": equilibrium_temperature(r["flux"], albedo=albedo, regime=regime)}
    dense = [to_row(r) for r in dense_raw]
    n = max(2, min(int(n_req), len(dense_raw)))
    idx = np.linspace(0, len(dense_raw) - 1, n).round().astype(int)
    rows = [dense[i] for i in idx]
    return {"rows": rows, "dense": dense, "albedo": albedo, "regime": regime}


# ------------------------------------------------------------- MIST stars ---
def api_star_status():
    return {"ready": _GRID["grid"] is not None,
            "loading": _GRID["loading"], "error": _GRID["error"],
            "n_tracks": _GRID["n_tracks"],
            "wd_ready": _GRID["wd_grid"] is not None,
            "wd_error": _GRID["wd_error"],
            "n_wd_tracks": _GRID["n_wd_tracks"],
            "wdcool_ready": _GRID["cool_grid"] is not None,
            "wdcool_error": _GRID["cool_error"],
            "n_cool_sequences": _GRID["n_cool_sequences"]}


def api_star_estimate(body):
    """Returns (payload, status): 503 with a loading notice while the grid is
    still being built (the client maps 503 to a retry hint)."""
    if _GRID["grid"] is None:
        _grid_getter()
        return {"ready": False, "loading": _GRID["loading"],
                "error": _GRID["error"]}, 503
    mass_msun = _body_float(body, "mass_msun", 1.29)
    feh = _body_float(body, "feh", 0.10)
    age_gyr = _body_float(body, "age_gyr", 1.26)
    try:
        p = _evaluate_stellar(mass_msun, feh, age_gyr * 1e9)
    except ValueError as e:
        # out-of-grid mass/feh/age is a client error, not a server crash
        raise HttpError(400, str(e))
    return {"ready": True,
            "mass_msun": p.mass_msun,
            "radius_km": p.radius_m / 1000.0,
            "radius_rsun": p.radius_m / R_SUN,
            "luminosity_lsun": p.luminosity_w / L_SUN,
            "teff_k": p.teff_k,
            "mdot_msun_yr": p.mdot_msun_per_yr,
            "cumulative_loss_msun": mass_msun - p.mass_msun}, 200


# ------------------------------------------------------------- star editor ---
def api_star_preview(body):
    """Non-destructive editor preview: evaluate the CURRENT draft, never
    write the workspace or save file. Same scientific inputs as star_edit."""
    name = _body_str(body, "name", required=True)
    b = SYSTEM.bodies.get(name)
    if b is None:
        raise HttpError(404, f"no body '{name}'")
    if b.kind != STAR:
        raise HttpError(400, "只能预览恒星")
    forbidden = {"mass_msun", "radius_rsun", "luminosity_lsun", "teff_k",
                 "use_mist"} & set(body)
    if forbidden:
        raise HttpError(400, "当前质量/半径/光度/有效温度是 MIST 输出,只读")
    mini = _body_float(body, "mini_msun", b.extra.get("mini_msun", b.mass_kg / M_SUN))
    feh = _body_float(body, "feh", b.extra.get("feh", 0.0))
    age0 = _body_float(body, "age0_gyr", b.extra.get("age0_gyr", 1.0))
    if not np.all(np.isfinite([mini, feh, age0])) or mini <= 0 or age0 < 0:
        raise HttpError(400, "MIST 输入须为有限值,初始质量为正,年龄非负")
    extra = dict(b.extra)
    use_cool = body.get("use_wdcool", "wd_mass_msun" in b.extra)
    if not isinstance(use_cool, bool):
        raise HttpError(400, "use_wdcool must be boolean")
    if use_cool:
        wd_mass = _body_float(body, "wd_mass_msun",
                              b.extra.get("wd_mass_msun", b.mass_kg / M_SUN))
        formation = _body_float(body, "wd_formation_age_gyr",
                                b.extra.get("wd_formation_age_gyr", 0.0))
        envelope = _body_str(body, "wd_envelope",
                             b.extra.get("wd_envelope", "thick"))
        if not np.all(np.isfinite([wd_mass, formation])) or wd_mass <= 0 \
                or formation < 0 or envelope not in ("thick", "thin"):
            raise HttpError(400, "WDCool 输入无效")
        extra.update({"wd_mass_msun": wd_mass,
                      "wd_formation_age_gyr": formation,
                      "wd_envelope": envelope})
    else:
        for key in ("wd_mass_msun", "wd_formation_age_gyr", "wd_envelope"):
            extra.pop(key, None)
    age_yr = age0 * 1e9 + WS.sim.t_s / (365.25 * DAY)
    try:
        p = _evaluate_stellar(mini, feh, age_yr,
                              body=SimpleNamespace(extra=extra))
    except ValueError as e:
        raise HttpError(400, str(e))
    from o2xygen.lifecycle import resolve_stellar, segments_with_wd_stage
    meta = resolve_stellar(mini, feh, age_yr, _grid_getter(),
                           _GRID["wd_grid"], _GRID["cool_grid"], extra)
    if meta["model"] == "mist":
        phase = _GRID["grid"].phase_at(mini, feh, age_yr)
    else:
        phase = {"key": "wd", "label": "白矮星", "color": "#c9d6ff"}
    segments = _GRID["grid"].phase_segments(mini, feh)
    segments = segments_with_wd_stage(segments, meta["formation_age_yr"])
    return {"name": name, "mass_msun": p.mass_msun,
            "radius_rsun": p.radius_m / R_SUN,
            "luminosity_lsun": p.luminosity_w / L_SUN,
            "teff_k": p.teff_k, "mdot_msun_yr": p.mdot_msun_per_yr,
            "cumulative_loss_msun": mini - p.mass_msun,
            "model": meta["model"], "wd_mass_msun": meta["wd_mass_msun"],
            "formation_age_gyr": None if meta["formation_age_yr"] is None
                                   else meta["formation_age_yr"] / 1e9,
            "covered_by_mist3": meta["covered_by_mist3"],
            "cooling_age_gyr": None if meta["cooling_age_yr"] is None
                                 else meta["cooling_age_yr"] / 1e9,
            "phase": phase, "phase_segments": segments}


@_state_write
def api_star_edit(body):
    """Save a stellar draft from edit mode. Only MIST inputs (initial mass,
    Fe/H, epoch age) and spin are editable. Current mass/radius/luminosity/
    Teff are MIST OUTPUTS and are never accepted as editable inputs. Off-grid
    inputs are clamped to the nearest covered point by MistGrid.
    Relative position/velocity remain immutable; saving starts a new
    rest-barycentric conservation epoch with an empty wind ledger."""
    if _evolution_active():
        raise HttpError(409, "推演进行中,不能编辑恒星")
    name = _body_str(body, "name", required=True)
    b = SYSTEM.bodies.get(name)
    if b is None:
        raise HttpError(404, f"no body '{name}'")
    if b.kind != STAR:
        raise HttpError(400, "只能编辑恒星")
    forbidden = {"mass_msun", "radius_rsun", "luminosity_lsun", "teff_k",
                 "use_mist"} & set(body)
    if forbidden:
        raise HttpError(400, "当前质量/半径/光度/有效温度是 MIST 输出,只读")
    mini = _body_float(body, "mini_msun", b.extra.get("mini_msun", b.mass_kg / M_SUN))
    feh = _body_float(body, "feh", b.extra.get("feh", 0.0))
    age0 = _body_float(body, "age0_gyr", b.extra.get("age0_gyr", 1.0))
    period_h = _body_float(body, "spin_period_h",
                           (b.rotation_period_s or 0.0) / 3600.0)
    if not all(np.isfinite([mini, feh, age0, period_h])):
        raise HttpError(400, "恒星参数必须为有限数值")
    if mini <= 0 or age0 < 0 or period_h < 0:
        raise HttpError(400, "初始质量须为正,年龄/自转周期不得为负")
    use_cool = body.get("use_wdcool", "wd_mass_msun" in b.extra)
    if not isinstance(use_cool, bool):
        raise HttpError(400, "use_wdcool must be boolean")
    wd_mass = wd_formation = None
    wd_envelope = "thick"
    if use_cool:
        # These are WDCool INPUTS, not MIST outputs, and are used only when
        # the WD mass is outside MIST III's coverage.
        wd_mass = _body_float(body, "wd_mass_msun",
                              b.extra.get("wd_mass_msun", b.mass_kg / M_SUN))
        wd_formation = _body_float(
            body, "wd_formation_age_gyr",
            b.extra.get("wd_formation_age_gyr", max(0.0, age0 - 0.1)))
        wd_envelope = _body_str(body, "wd_envelope",
                                b.extra.get("wd_envelope", "thick"))
        if not np.all(np.isfinite([wd_mass, wd_formation])) \
                or wd_mass <= 0.0 or wd_formation < 0.0:
            raise HttpError(400, "WDCool 质量须为正,形成年龄不得为负")
        if wd_envelope not in ("thick", "thin"):
            raise HttpError(400, "WDCool 包层仅支持 thick/thin")
    axis = np.asarray(body.get("spin_axis", list(b.spin_axis)), dtype=float)
    if axis.shape != (3,) or not np.all(np.isfinite(axis)) \
            or np.linalg.norm(axis) < 1e-15:
        raise HttpError(400, "自转轴必须为三个有限且非零的数值")
    axis = axis / np.linalg.norm(axis)
    rate = 2.0 * np.pi / (period_h * 3600.0) if period_h > 0.0 else 0.0

    # Evaluate against a draft, not the live body: a loading grid or an
    # off-grid draft must leave the current world byte-for-byte untouched.
    extra = dict(b.extra)
    extra.update({"mini_msun": mini, "feh": feh, "age0_gyr": age0})
    if use_cool:
        extra.update({"wd_mass_msun": wd_mass,
                      "wd_formation_age_gyr": wd_formation,
                      "wd_envelope": wd_envelope})
    else:
        for key in ("wd_mass_msun", "wd_formation_age_gyr", "wd_envelope"):
            extra.pop(key, None)
    grid = _grid_getter()
    if grid is None:
        raise HttpError(503, "MIST 网格尚未就绪")
    try:
        p = _evaluate_stellar(
            mini, feh, age0 * 1e9 + WS.sim.t_s / (365.25 * DAY),
            body=SimpleNamespace(extra=extra))
    except ValueError as e:
        raise HttpError(400, str(e))

    snapshot = WS.snapshot_for_save()
    world_name = CURRENT_WORLD
    try:
        with WS.lock:
            b.extra.clear()
            b.extra.update(extra)
            # current properties are always computed, never user-supplied
            b.mass_kg = p.mass_msun * M_SUN
            b.radius_m = p.radius_m
            b.luminosity_w = p.luminosity_w
            b.extra["teff_k"] = p.teff_k
            b.extra["luminosity_w"] = b.luminosity_w
            b.set_spin_vector(axis * rate, b.spin_phase_rad)
            WS.sim.update_masses({name: b.mass_kg}, record_wind=False)
            # A manual edit is NOT a wind event. Establish a new closed-system
            # baseline and discard checkpoints in the old inertial frame.
            WS.sim.reset_conservation_epoch(recenter=True)
            _mark_pose_changed(WS)
        world_mod.save_world(WS.snapshot_for_save(), _world_path(world_name))
    except Exception:
        _rollback_workspace(snapshot, world_name)
        raise
    return {"ok": True, "body": body_json(b)}


# ------------------------------------------------------- non-star editing ---
@_state_write
def api_body_edit(body):
    """Commit non-star mass/albedo/RGB/spin/atmosphere inputs.

    Position and velocity are never silently translated or boosted. A mass
    change starts a new conservation baseline and can change the future orbit;
    the editor must not pretend that a new mass has identical future dynamics.
    """
    if _evolution_active():
        raise HttpError(409, "推演进行中,不能编辑天体")
    name = _body_str(body, "name", required=True)
    b = SYSTEM.bodies.get(name)
    if b is None:
        raise HttpError(404, f"no body '{name}'")
    if b.kind not in (BODY, COMET):
        raise HttpError(400, "此接口仅编辑非恒星天体")
    period_h = _body_float(body, "spin_period_h", (b.rotation_period_s or 0) / 3600)
    phase_deg = _body_float(body, "spin_phase_deg", np.degrees(b.spin_phase_rad))
    mass_kg_input = _body_float(body, "mass_kg", None)
    current_particle_mass = float(
        WS.sim.sim.particles[WS.sim._index[name]].m)
    default_mass = current_particle_mass if b.kind == COMET else b.mass_kg
    mass_earth = _body_float(body, "mass_earth", default_mass / M_EARTH)
    albedo = _body_float(body, "albedo", b.albedo)
    _finite([period_h, phase_deg, albedo] +
            ([mass_kg_input] if mass_kg_input is not None else [mass_earth]))
    if period_h < 0.0:
        raise HttpError(400, "自转周期不得为负；0 表示不自转")
    if (mass_kg_input is not None and mass_kg_input <= 0.0) \
            or (mass_kg_input is None and mass_earth <= 0.0) \
            or not 0.0 <= albedo <= 1.0:
        raise HttpError(400, "质量须为正，反照率须在 0–1")
    try:
        color_rgb = normalize_color_rgb(body.get("color_rgb", b.extra.get("color_rgb")))
    except ValueError as e:
        raise HttpError(400, str(e))
    axis = np.asarray(body.get("spin_axis", b.spin_axis), dtype=float)
    if axis.shape != (3,) or not np.all(np.isfinite(axis)) or np.linalg.norm(axis) < 1e-15:
        raise HttpError(400, "自转轴必须为三个有限且非零的数值")
    axis = axis / np.linalg.norm(axis)
    atmosphere = body.get("atmosphere", b.extra.get("atmosphere"))
    if b.kind == COMET and atmosphere is not None:
        raise HttpError(400, "彗星不能配置大气")
    try:
        atmosphere = normalize_atmosphere(atmosphere)
    except ValueError as e:
        raise HttpError(400, str(e))
    mass_kg = mass_kg_input if mass_kg_input is not None else mass_earth * M_EARTH
    _finite([mass_kg])
    comet_config = None
    if b.kind == COMET:
        from o2xygen.comet import normalize_comet_config
        old_cfg = b.extra.get("comet", {})
        draft_cfg = dict(old_cfg)
        requested_cfg = body.get("comet", {})
        if not isinstance(requested_cfg, dict):
            raise HttpError(400, "comet 参数必须是对象")
        draft_cfg.update(requested_cfg)
        # A mass/volatile-fraction edit defines a new inventory baseline.
        # Other activity edits must NOT refill an already exhausted nucleus.
        try:
            reset_inventory = mass_kg != current_particle_mass or (
                "volatile_fraction" in requested_cfg and
                float(requested_cfg["volatile_fraction"]) !=
                float(old_cfg.get("volatile_fraction", 0.5)))
            comet_config = normalize_comet_config(
                draft_cfg, mass_kg=mass_kg, reset_inventory=reset_inventory)
        except (TypeError, ValueError) as e:
            raise HttpError(400, str(e))
    snapshot = WS.snapshot_for_save()
    world_name = CURRENT_WORLD
    try:
        with WS.lock:
            # Editing spin creates a new phase definition at the CURRENT live
            # epoch, not at the old save epoch. Snapshot rebasing preserves it.
            b.set_spin_vector(axis * (2*np.pi / (period_h*3600) if period_h else 0),
                              np.radians(phase_deg))
            spins = WS._spin_map(WS.sim.t_s)
            spins[name] = {"w": b.spin_vector(), "phase": b.spin_phase_rad}
            WS._write_live_spins(spins, WS.sim.t_s)
            particle = WS.sim.sim.particles[WS.sim._index[name]]
            if float(particle.m) != mass_kg:
                WS.sim.update_masses({name: mass_kg}, record_wind=False)
                WS.sim.wind.clear(WS.sim.t_s)
                WS.sim._cp_times = [float(WS.sim.t_s)]
                WS.sim._cp_snaps = [WS.sim._snapshot()]
            b.mass_kg = mass_kg
            b.albedo = albedo
            b.extra["color_rgb"] = color_rgb
            if comet_config is not None:
                b.extra["comet"] = comet_config
            if atmosphere is None:
                b.extra.pop("atmosphere", None)
            else:
                b.extra["atmosphere"] = atmosphere
        world_mod.save_world(WS.snapshot_for_save(), _world_path(world_name))
    except Exception:
        _rollback_workspace(snapshot, world_name)
        raise
    return {"ok": True, "body": body_json(b)}


def api_body_preview(body):
    """Validate a non-star draft; no catalog, simulation or file mutation."""
    name = _body_str(body, "name", required=True)
    b = SYSTEM.bodies.get(name)
    if b is None or b.kind not in (BODY, COMET):
        raise HttpError(404, "no non-stellar body for preview")
    if b.kind == COMET and body.get("atmosphere") is not None:
        raise HttpError(400, "彗星不能配置大气")
    try:
        atmosphere = normalize_atmosphere(body.get("atmosphere"))
        tau = SphericalAtmosphere(b.radius_m, atmosphere).vertical_optical_depth().tolist() \
            if atmosphere is not None else None
        return {"ok": True, "atmosphere": atmosphere, "zenith_optical_depth": tau}
    except ValueError as e:
        raise HttpError(400, str(e))


# ------------------------------------------------------------ delete body ---
@_state_write
def api_body_delete(body):
    """Delete one body and its observation points at the current live epoch.

    Membership edits preserve every remaining body's absolute p/v: no
    alignment and no Galilean boost. Like body creation, deletion starts a
    fresh wind ledger and checkpoint history rather than inventing wind.
    """
    if _evolution_active():
        raise HttpError(409, "推演进行中,不能删除天体")
    name = _body_str(body, "name", required=True)
    if body.get("confirm") is not True:
        raise HttpError(400, "删除天体需要明确确认")
    with WS.lock:
        if name not in SYSTEM.bodies:
            raise HttpError(404, f"no body '{name}'")
        current = WS.snapshot_for_save()     # RLock: one atomic current epoch
        current.bodies.pop(name)
        removed = [p["name"] for p in current.observation_points
                   if p["body"] == name]
        current.observation_points = [p for p in current.observation_points
                                      if p["body"] != name]
        if current.origin == name:
            current.origin = None
        current.wind.clear(0.0)              # snapshot_for_save rebased to t=0
        world_mod.save_world(current, _world_path(CURRENT_WORLD))
        remaining = len(current.bodies)
    _rebuild(_load_system(CURRENT_WORLD), CURRENT_WORLD)
    return {"ok": True, "name": name, "remaining_bodies": remaining,
            "removed_observations": removed}


# ------------------------------------------------------------- pipeline -----
def api_pipeline(body):
    """One-click solve: 结构 -> 大气/光学厚度 -> 温度表 (synchronous v1)."""
    name = _body_str(body, "body", required=True)
    span_days = _body_float(body, "span_days", 3652.5)
    n_samples = _body_float(body, "n_samples", 13)
    b = SYSTEM.bodies.get(name)
    if b is None:
        raise HttpError(404, f"no body '{name}'")
    stages = []
    t0 = time.time()
    cmf = float(b.extra.get("cmf", 0.3))
    sreq = {"mass_earth": b.mass_kg / M_EARTH, "cmf": cmf,
            "rotation_h": (b.rotation_period_s or 24 * 3600) / 3600.0}
    stages.append({"name": "结构与尺寸", "status": "done",
                   "result": api_structure(name, sreq)})
    stages.append({"name": "大气与光学厚度", "status": "done",
                   "result": {"tau0": b.extra.get("atm", {}).get("tau0", 0.32),
                              "note": "气柱幂律 (ExoMol-class 光学厚度待接入)"}})
    treq = {"albedo": b.albedo, "span_days": span_days, "n": n_samples}
    stages.append({"name": "温度表", "status": "done",
                   "result": api_temperature(name, treq)})
    return {"body": name, "stages": stages,
            "elapsed_s": time.time() - t0}


# ------------------------------------------------------------- add body -----
M_JUPITER = 1.89813e27


def _finite(values, message="参数必须为有限数值"):
    if not np.all(np.isfinite(np.asarray(values, dtype=float))):
        raise HttpError(400, message)


def _body_draft(data: dict):
    """Validate a candidate's intrinsic inputs without changing the world."""
    name = _body_str(data, "name", required=True).strip()
    kind = _body_str(data, "kind", BODY)
    if not name or kind not in (STAR, BODY, COMET):
        raise HttpError(400, "名称不能为空,类型须为恒星、非恒星或彗星")
    if "/" in name or len(name) > 120:
        raise HttpError(400, "名称不得包含 '/' 且长度不得超过 120 个字符")
    if name in SYSTEM.bodies:
        raise HttpError(400, "名称已存在")
    star_out = nonstar_out = None
    if kind == STAR:
        mini = _body_float(data, "mini_msun", 1.0)
        feh = _body_float(data, "feh", 0.0)
        age0 = _body_float(data, "age0_gyr", 1.0)
        period_h = _body_float(data, "spin_period_h", 24.0)
        _finite([mini, feh, age0, period_h])
        if mini <= 0.0 or age0 < 0.0 or period_h < 0.0:
            raise HttpError(400, "初始质量须为正,年龄/自转周期不得为负")
        axis = np.asarray(data.get("spin_axis", [0.0, 0.0, 1.0]), dtype=float)
        if axis.shape != (3,) or not np.all(np.isfinite(axis)) \
                or np.linalg.norm(axis) < 1e-15:
            raise HttpError(400, "自转轴必须为三个有限且非零的数值")
        axis /= np.linalg.norm(axis)
        extra = {"mini_msun": mini, "feh": feh, "age0_gyr": age0}
        use_cool = data.get("use_wdcool", False)
        if not isinstance(use_cool, bool):
            raise HttpError(400, "use_wdcool must be boolean")
        if use_cool:
            wm = _body_float(data, "wd_mass_msun", mini)
            wf = _body_float(data, "wd_formation_age_gyr", max(0.0, age0 - 0.1))
            env = _body_str(data, "wd_envelope", "thick")
            _finite([wm, wf])
            if wm <= 0.0 or wf < 0.0 or env not in ("thick", "thin"):
                raise HttpError(400, "WDCool 输入无效")
            extra.update({"wd_mass_msun": wm, "wd_formation_age_gyr": wf,
                          "wd_envelope": env})
        if _grid_getter() is None:
            raise HttpError(503, "MIST 网格尚未就绪")
        try:
            p = _evaluate_stellar(mini, feh,
                                  age0 * 1e9 + WS.sim.t_s / (365.25 * DAY),
                                  body=SimpleNamespace(extra=extra))
        except ValueError as e:
            raise HttpError(400, str(e))
        mass, radius, lum = p.mass_msun * M_SUN, p.radius_m, p.luminosity_w
        extra.update({"teff_k": p.teff_k, "luminosity_w": lum})
        rate = 2.0 * np.pi / (period_h * 3600.0) if period_h > 0.0 else 0.0
        candidate = Body(name, STAR, mass_kg=mass, radius_m=radius,
                         luminosity_w=lum, spin_axis=axis,
                         spin_rate_rad_s=rate, extra=extra)
        from o2xygen.lifecycle import resolve_stellar
        meta = resolve_stellar(mini, feh, age0 * 1e9 + WS.sim.t_s / (365.25 * DAY),
                               _grid_getter(), _GRID["wd_grid"],
                               _GRID["cool_grid"], extra)
        star_out = {"mass_msun": p.mass_msun, "radius_rsun": radius / R_SUN,
                    "luminosity_lsun": lum / L_SUN, "teff_k": p.teff_k,
                    "mdot_msun_yr": p.mdot_msun_per_yr,
                    "cumulative_loss_msun": mini - p.mass_msun,
                    "model": meta["model"]}
    else:
        mv = _body_float(data, "mass_value", 1.0)
        rv = _body_float(data, "radius_value", 1.0)
        albedo = _body_float(data, "albedo", 0.2)
        period_h = _body_float(data, "spin_period_h", 24.0)
        phase_deg = _body_float(data, "spin_phase_deg", 0.0)
        axis = np.asarray(data.get("spin_axis", [0.0, 0.0, 1.0]), dtype=float)
        _finite([period_h, phase_deg])
        if period_h < 0.0 or axis.shape != (3,) or not np.all(np.isfinite(axis)) \
                or np.linalg.norm(axis) < 1e-15:
            raise HttpError(400, "自转周期不得为负，自转轴必须为三个有限且非零的数值")
        axis = axis / np.linalg.norm(axis)
        atmosphere = data.get("atmosphere")
        if kind == COMET and atmosphere is not None:
            raise HttpError(400, "彗星不能配置大气")
        try:
            atmosphere = normalize_atmosphere(atmosphere)
        except ValueError as e:
            raise HttpError(400, str(e))
        mu = _body_str(data, "mass_unit", "earth")
        ru = _body_str(data, "radius_unit", "earth")
        _finite([mv, rv, albedo])
        if mv <= 0.0 or rv <= 0.0 or not (0.0 <= albedo <= 1.0):
            raise HttpError(400, "质量/半径须为正,反照率须在 0–1")
        if mu not in ("earth", "jupiter", "kg") or ru not in ("earth", "km"):
            raise HttpError(400, "未知质量或半径单位")
        mass = (mv if mu == "kg" else
                mv * (M_EARTH if mu == "earth" else M_JUPITER))
        radius = rv * R_EARTH_MEAN if ru == "earth" else rv * 1000.0
        rho = 3.0 * mass / (4.0 * np.pi * radius**3)
        _finite([mass, radius, rho], "派生质量/半径/密度必须为有限数值")
        candidate = Body(name, kind, mass_kg=mass, radius_m=radius,
                         albedo=albedo, spin_axis=axis,
                         spin_rate_rad_s=2*np.pi/(period_h*3600) if period_h else 0.0,
                         spin_phase_rad=np.radians(phase_deg))
        if kind == COMET:
            from o2xygen.comet import normalize_comet_config
            try:
                candidate.extra["comet"] = normalize_comet_config(
                    data.get("comet"), mass_kg=mass, reset_inventory=True)
            except (TypeError, ValueError) as e:
                raise HttpError(400, str(e))
        try:
            candidate.extra["color_rgb"] = normalize_color_rgb(data.get("color_rgb"))
        except ValueError as e:
            raise HttpError(400, str(e))
        if atmosphere is not None:
            candidate.extra["atmosphere"] = atmosphere
        nonstar_out = {"mean_density_kg_m3": rho, "mean_density_g_cm3": rho / 1000.0,
                       "surface_gravity_m_s2": G * mass / radius**2,
                       "escape_velocity_m_s": np.sqrt(2.0 * G * mass / radius)}
    return candidate, star_out, nonstar_out


def _draft_placement(data: dict, mass_kg: float, radius_m: float | None = None):
    """Pure direct/two-body placement; no hierarchy is created or persisted."""
    placement = _body_str(data, "placement", "direct")
    parent = parent_p = parent_radius = None
    parent_kind = parent_teff = None
    a_m = period = peri = apo = None
    roche = None
    orbit_points, major_axis = [], []
    if placement == "direct":
        xyz = [_body_float(data, k, 0.0) for k in ("x_au", "y_au", "z_au")]
        speed = _body_float(data, "speed_km_s", 0.0)
        az = _body_float(data, "speed_azimuth_deg", 0.0)
        el = _body_float(data, "speed_elevation_deg", 0.0)
        _finite(xyz + [speed, az, el])
        if speed < 0.0 or not (0.0 <= az <= 360.0) \
                or not (-90.0 <= el <= 90.0):
            raise HttpError(400, "速度不得为负,方位角 0–360°,高度角 −90–90°")
        pos = np.asarray(xyz) * AU
        az, el = np.radians([az, el])
        unit = np.array([np.cos(el) * np.cos(az),
                         np.cos(el) * np.sin(az), np.sin(el)])
        vel = speed * 1000.0 * unit
    elif placement == "orbit":
        parent = _body_str(data, "parent", required=True)
        if parent not in SYSTEM.bodies:
            raise HttpError(400, "母星不存在")
        a_value = _body_float(data, "a_value", None)
        if a_value is None:                    # legacy AU-only callers
            a = _body_float(data, "a_au", 1.0) * AU
        else:
            a_unit = _body_str(data, "a_unit", "au")
            if a_unit not in ("au", "km"):
                raise HttpError(400, "半长轴单位须为 AU 或 km")
            a = a_value * (AU if a_unit == "au" else 1000.0)
        a_m = a
        e = _body_float(data, "e", 0.0)
        inc = _body_float(data, "inc_deg", 0.0)
        raan = _body_float(data, "raan_deg", 0.0)
        argp = _body_float(data, "argp_deg", 0.0)
        phase = _body_float(data, "phase_pct", 0.0)
        _finite([a, e, inc, raan, argp, phase])
        if a <= 0.0 or not (0.0 <= e < 1.0) or not (0.0 <= inc <= 180.0) \
                or not (0.0 <= raan <= 360.0) or not (0.0 <= argp <= 360.0) \
                or not (0.0 <= phase <= 100.0):
            raise HttpError(400, "轨道须为束缚椭圆,角度 0–360°,相位 0–100%")
        states = WS.sim.live_state()
        rp, vp = states[parent]
        mp = WS.sim.sim.particles[WS.sim._index[parent]].m
        parent_radius = float(SYSTEM.bodies[parent].radius_m)
        parent_kind = SYSTEM.bodies[parent].kind
        parent_teff = float(SYSTEM.bodies[parent].extra.get("teff_k", 5772.0))
        mu = G * (mp + mass_kg)       # ONLY parent + candidate, by user spec
        base = Elements(a_m=a, e=e, inc=np.radians(inc),
                        raan=np.radians(raan), argp=np.radians(argp))
        current = Elements(a_m=a, e=e, inc=np.radians(inc),
                           raan=np.radians(raan), argp=np.radians(argp),
                           m0=2.0 * np.pi * phase / 100.0)
        rrel, vrel = elements_to_state(current, mu, 0.0)
        pos, vel, parent_p = rp + rrel, vp + vrel, rp.copy()
        n = np.sqrt(mu / a**3)
        period, peri, apo = 2.0 * np.pi / n / DAY, a * (1.0 - e), a * (1.0 + e)
        for E in np.linspace(0.0, 2.0 * np.pi, 129):
            r, _ = elements_to_state(base, mu, (E - e * np.sin(E)) / n)
            orbit_points.append([float(x) for x in rp + r])
        major_axis = [orbit_points[0], orbit_points[64]]
        if radius_m is not None and parent_radius > 0.0 and radius_m > 0.0 \
                and mp > 0.0 and mass_kg > 0.0:
            candidate_limit = parent_radius * (mp / mass_kg) ** (1.0 / 3.0)
            parent_limit = radius_m * (mass_kg / mp) ** (1.0 / 3.0)
            # MIST returns NumPy scalars; np.bool_ is not JSON serializable.
            candidate_bad = bool(peri < candidate_limit)
            parent_bad = bool(peri < parent_limit)
            messages = []
            if candidate_bad:
                messages.append("被添加天体的近日点低于母星的刚体洛希极限")
            if parent_bad:
                messages.append("母星将位于被添加天体的刚体洛希极限内")
            roche = {"candidate_limit_m": float(candidate_limit),
                     "parent_limit_m": float(parent_limit),
                     "candidate_violation": candidate_bad,
                     "parent_violation": parent_bad,
                     "messages": messages}
    else:
        raise HttpError(400, "未知放置方式")
    _finite([*pos, *vel], "派生位置/速度必须为有限数值")
    return {"p": [float(x) for x in pos], "v": [float(x) for x in vel],
            "parent": parent,
            "parent_p": None if parent_p is None else [float(x) for x in parent_p],
            "parent_radius_m": parent_radius,
            "parent_kind": parent_kind, "parent_teff_k": parent_teff,
            "a_m": a_m, "roche": roche,
            "period_days": period, "periapsis_m": peri, "apoapsis_m": apo,
            "orbit_points": orbit_points, "major_axis": major_axis}


def _draft_response(data: dict):
    candidate, star, nonstar = _body_draft(data)
    with WS.lock:
        placement = _draft_placement(data, candidate.mass_kg, candidate.radius_m)
    return {"kind": candidate.kind, "name": candidate.name,
            "mass_kg": candidate.mass_kg, "radius_m": candidate.radius_m,
            "albedo": candidate.albedo, "star": star, "nonstar": nonstar,
            **placement}


def api_add_body_preview(body):
    """Non-destructive draft evaluation: no System, simulation or save writes."""
    return _draft_response(body)


@_state_write
def api_add_body(body):
    if _evolution_active():
        raise HttpError(409, "推演进行中,不能添加天体")
    if body.get("confirm") is not True:
        raise HttpError(400, "添加天体需要明确确认")
    with WS.lock:
        candidate, _, _ = _body_draft(body)
        placement = _draft_placement(body, candidate.mass_kg)
    snapshot = WS.snapshot_for_save()
    world_name = CURRENT_WORLD
    try:
        with WS.lock:
            candidate.pos0 = np.asarray(placement["p"], dtype=float)
            candidate.vel0 = np.asarray(placement["v"], dtype=float)
            candidate.extra["placed_at_s"] = WS.sim.t_s
            SYSTEM.add(candidate)
            WS.sim.sim.add(m=candidate.mass_kg, x=candidate.pos0[0],
                           y=candidate.pos0[1], z=candidate.pos0[2],
                           vx=candidate.vel0[0], vy=candidate.vel0[1],
                           vz=candidate.vel0[2])
            WS.sim._order.append(candidate.name)
            WS.sim._index[candidate.name] = len(WS.sim._order) - 1
            # Membership edits start a fresh wind history, not an alignment
            # or Galilean boost. Rebuild checkpoints and reload for a new dt.
            WS.sim.wind.clear(float(WS.sim.t_s))
            WS.sim._cp_times = [float(WS.sim.t_s)]
            WS.sim._cp_snaps = [WS.sim._snapshot()]
        world_mod.save_world(WS.snapshot_for_save(), _world_path(world_name))
    except Exception:
        _rollback_workspace(snapshot, world_name)
        raise
    _rebuild(_load_system(world_name), world_name)
    return {"ok": True, "name": candidate.name,
            "body": body_json(SYSTEM.bodies[candidate.name])}


# ------------------------------------------------------------- evolution ----
@_state_write
def api_evolve_start(body):
    if _evolution_active():
        raise HttpError(409, "已有推演在进行中")
    duration_days = _body_float(body, "duration_days", required=True)
    speed_days_per_s = _body_float(body, "speed_days_per_s", required=True)
    save_enabled = body.get("save_enabled", True)
    if type(save_enabled) is not bool:
        raise HttpError(400, "字段 'save_enabled' 必须为布尔值")
    if duration_days <= 0:
        raise HttpError(400, "推演时长必须为正")
    if not (speed_days_per_s > 0 or speed_days_per_s == -1):
        raise HttpError(400, "推演速度必须为正或全速哨兵 -1")
    try:
        job = EvolutionJob(WS, _world_path(CURRENT_WORLD),
                           duration_days, speed_days_per_s, save_enabled)
    except ValueError as e:
        raise HttpError(400, str(e))
    job.start()
    _EVOLUTION["job"] = job
    return job.status()


def api_evolve_pause():
    j = _job_or_404()
    j.pause()
    return j.status()


def api_evolve_resume():
    job = _job_or_404()
    job.resume()
    return job.status()


@_state_write
def api_evolve_cancel():
    # per spec: only a PAUSED evolution may be cancelled outright; cancelling
    # ROLLS BACK to the synchronous pause save - the live workspace is rebuilt
    # from the save file so memory and disk can never diverge
    j = _job_or_404()
    if j.state != "paused":
        raise HttpError(409, "必须先暂停才能取消推演")
    j.cancel()
    j.wait(timeout=30)
    status = j.status()
    _rebuild(_load_system(CURRENT_WORLD), CURRENT_WORLD)
    return status


def api_evolve_speed(body):
    # per spec: speed may change ONLY while paused
    j = _job_or_404()
    if j.state != "paused":
        raise HttpError(409, "必须先暂停才能修改推演速度")
    speed_days_per_s = _body_float(body, "speed_days_per_s", required=True)
    if not (speed_days_per_s > 0 or speed_days_per_s == -1):
        raise HttpError(400, "推演速度必须为正或全速哨兵 -1")
    j.set_speed(speed_days_per_s)
    return j.status()


def api_evolve_status():
    j = _EVOLUTION["job"]
    return j.status() if j is not None else {"state": "idle"}


def api_debug_metrics():
    """Diagnostics: checkpoint archive size, process RSS, sim clock."""
    return {"checkpoints": len(WS.sim._cp_times),
            "sim_t_days": WS.sim.t_s / DAY,
            "checkpoint_span_days": (WS.sim._cp_times[-1] - WS.sim._cp_times[0]) / DAY if WS.sim._cp_times else 0,
            "conservation": WS.state_at(None)["conservation"],
            "rss_mb": _rss_mb()}


def _rss_mb() -> float:
    """Process RSS in MB without psutil: psapi on Windows, resource on POSIX."""
    try:                                        # Windows: psapi
        import ctypes
        from ctypes import wintypes

        class _PMC(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD),
                        ("PageFaultCount", wintypes.DWORD),
                        ("PeakWorkingSetSize", ctypes.c_size_t),
                        ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t),
                        ("PeakPagefileUsage", ctypes.c_size_t)]

        counters = _PMC()
        counters.cb = ctypes.sizeof(_PMC)
        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        # NB: ctypes defaults truncate/overflow the 64-bit pseudo-handle
        # (ERROR_INVALID_HANDLE / OverflowError) - declare both sides
        get_mem = ctypes.windll.psapi.GetProcessMemoryInfo
        get_mem.argtypes = [wintypes.HANDLE, ctypes.POINTER(_PMC),
                            wintypes.DWORD]
        get_mem.restype = wintypes.BOOL
        if get_mem(k32.GetCurrentProcess(), ctypes.byref(counters),
                   counters.cb):
            return counters.WorkingSetSize / 1e6
    except Exception:
        pass
    try:                                        # POSIX fallback
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e3
    except Exception:
        return -1.0


# ------------------------------------------------------------- worlds -------
def api_list_worlds():
    return {"worlds": _world_names(), "current": CURRENT_WORLD}


@_state_write
def api_world_load(body):
    if _evolution_active():
        raise HttpError(409, "推演进行中,不能切换世界")
    name = _body_str(body, "name", required=True)
    _rebuild(_load_system(name), name)
    return {"ok": True, "world": name}


@_state_write
def api_world_save(body):
    if _evolution_active():
        raise HttpError(409, "推演进行中,不能另存为(推演正在自动覆盖当前存档)")
    raw = _body_str(body, "name", required=True)
    name = _check_world_name(raw) if raw.strip() else CURRENT_WORLD
    # 另存为 = 备份当前物理状态:pos0/vel0 取实时状态,恒星 age0 相应推进,
    # 使读回的世界与新 epoch 自洽(与推演自动存档同一语义)
    path = world_mod.save_world(WS.snapshot_for_save(), _world_path(name))
    return {"ok": True, "world": path.stem}


@_state_write
def api_world_align(body):
    """Confirmed edit action: center the bodies and remove barycentric drift.

    A uniform translation plus Galilean boost preserves every relative state.
    Unlike ``reset_conservation_epoch`` this retains and transforms the escaped
    wind ledger; masses, ages and spins are untouched. The new epoch is saved.
    """
    if _evolution_active():
        raise HttpError(409, "推演进行中,不能对齐世界")
    if body.get("confirm") is not True:
        raise HttpError(400, "对齐操作需要明确确认")
    snapshot = WS.snapshot_for_save()
    world_name = CURRENT_WORLD
    try:
        with WS.lock:
            (shift, before, after, boost,
             velocity_before, velocity_after) = WS.sim.align_barycenter_to_origin()
            _mark_pose_changed(WS)
        world_mod.save_world(WS.snapshot_for_save(), _world_path(world_name))
    except Exception:
        _rollback_workspace(snapshot, world_name)
        raise
    return {"ok": True, "world": world_name,
            "translation_m": [float(x) for x in shift],
            "barycenter_before_m": [float(x) for x in before],
            "barycenter_after_m": [float(x) for x in after],
            "velocity_boost_m_s": [float(x) for x in boost],
            "barycenter_velocity_before_m_s": [float(x) for x in velocity_before],
            "barycenter_velocity_after_m_s": [float(x) for x in velocity_after]}


# ------------------------------------------------------------- astro frame ---
def api_get_astroframe():
    f = normalize_astro_frame(SYSTEM.astro_frame)
    return {**f,
            "current_jd_tt": f["epoch_jd_tt"] + WS.sim.t_s / DAY,
            "position_radec": position_radec(f)}


@_state_write
def api_save_astroframe(body):
    if _evolution_active():
        raise HttpError(409, "推演进行中,不能修改世界天文坐标")
    try:
        f = normalize_astro_frame(body)
    except (TypeError, ValueError) as e:
        raise HttpError(400, str(e))
    previous = SYSTEM.astro_frame
    try:
        SYSTEM.astro_frame = f
        WS.system.astro_frame = f
        # Metadata edits use the same epoch-consistent snapshot semantics as
        # 另存为/autosave; this also advances epoch_jd_tt correctly.
        world_mod.save_world(WS.snapshot_for_save(), _world_path(CURRENT_WORLD))
    except Exception:
        SYSTEM.astro_frame = previous
        WS.system.astro_frame = previous
        raise
    return api_get_astroframe()


# ------------------------------------------------------------- sky catalog ---
_SKY = {"catalog": None}


def _sky_catalog():
    if _SKY["catalog"] is None:
        from o2xygen.sky import HipparcosSky
        path = ROOT / ".data" / "hipparcos.npz"
        if not path.exists():
            raise HttpError(503, "Hipparcos catalog missing; run scripts/import_hipparcos.py")
        _SKY["catalog"] = HipparcosSky(path)
    return _SKY["catalog"]


def api_get_sky(query):
    """Real starfield for the selected body at the CURRENT sim time.
    The catalog is advanced from J1991.25 to the world's absolute epoch,
    reprojected for the observer's heliocentric ICRS position, then rotated
    back into world axes for Three.js. The synthetic Sun obeys the same
    magnitude cutoff as every catalog star."""
    body = (query.get("body") or [None])[0]
    if body is not None and body not in SYSTEM.bodies:
        raise HttpError(404, f"no body '{body}'")
    mlim = _query_float(query, "mlim")
    mlim = 8.0 if mlim is None else max(-5.0, min(12.0, mlim))
    with WS.lock:                             # snapshot only; no integration
        ps = WS.sim.sim.particles
        idx = WS.sim._index
        pos = np.array([p.xyz for p in ps])
        # ADR-0035: world_to_icrs_pc expects ABSOLUTE world coordinates.
        # The fixed world origin, not the moving barycenter, anchors the sky.
        r_world = pos[idx[body]] if body is not None else np.zeros(3)
        t_s = WS.sim.t_s
    return _sky_payload(r_world, t_s, body, mlim)


def _sky_payload(r_world, t_s, body=None, mlim=8.0):
    """Observer-centred real stars at an absolute world-space point."""
    frame = normalize_astro_frame(SYSTEM.astro_frame)
    observer = world_to_icrs_pc(frame, r_world, t_s)
    year = julian_year(frame, t_s)
    sky = _sky_catalog().observe(observer, year, mlim)
    dirs = quat_rotate(frame["world_to_icrs_quat_wxyz"], sky["dir_icrs"],
                       inverse=True)
    return {
        "body": body, "t_days": t_s / DAY, "year": year,
        "observer_helio_pc": [float(x) for x in observer],
        "mlim": mlim,
        "hip": [int(x) for x in sky["hip"]],
        "dir_x": [float(x) for x in dirs[:, 0]],
        "dir_y": [float(x) for x in dirs[:, 1]],
        "dir_z": [float(x) for x in dirs[:, 2]],
        "mag": [float(x) for x in sky["mag"]],
        "dist_pc": [float(x) for x in sky["dist_pc"]],
        "bv": [None if not np.isfinite(x) else float(x) for x in sky["bv"]],
        "sun_index": sky["sun_index"],
    }


# ------------------------------------------------------- observation points -
def api_list_observations():
    return {"points": [dict(p) for p in SYSTEM.observation_points]}


def _observation_or_404(name):
    for p in SYSTEM.observation_points:
        if p["name"] == name:
            return p
    raise HttpError(404, f"no observation point '{name}'")


@_state_write
def api_save_observation(body):
    if _evolution_active():
        raise HttpError(409, "推演进行中,不能编辑观察点")
    if body.get("confirm") is not True:
        raise HttpError(400, "保存观察点需要明确确认")
    try:
        p = normalize_point(body)
        validate_points([p], SYSTEM.bodies)
    except ValueError as e:
        raise HttpError(400, str(e))
    original = _body_str(body, "original_name", None)
    points = list(SYSTEM.observation_points)
    found = None
    if original is not None:
        for i, old in enumerate(points):
            if old["name"] == original:
                found = i
                break
        if found is None:
            raise HttpError(404, f"no observation point '{original}'")
    if any(q["name"] == p["name"] and q["name"] != original for q in points):
        raise HttpError(400, f"观察点名称已存在: {p['name']}")
    if found is None:
        points.append(p)
    else:
        points[found] = p
    previous = SYSTEM.observation_points
    try:
        SYSTEM.observation_points = points
        world_mod.save_world(WS.snapshot_for_save(), _world_path(CURRENT_WORLD))
    except Exception:
        SYSTEM.observation_points = previous
        WS.system.observation_points = previous
        raise
    return {"ok": True, "point": p,
            "points": [dict(q) for q in SYSTEM.observation_points]}


@_state_write
def api_delete_observation(body):
    if _evolution_active():
        raise HttpError(409, "推演进行中,不能删除观察点")
    if body.get("confirm") is not True:
        raise HttpError(400, "删除观察点需要明确确认")
    name = _body_str(body, "name", required=True)
    points = [p for p in SYSTEM.observation_points if p["name"] != name]
    if len(points) == len(SYSTEM.observation_points):
        raise HttpError(404, f"no observation point '{name}'")
    previous = SYSTEM.observation_points
    try:
        SYSTEM.observation_points = points
        world_mod.save_world(WS.snapshot_for_save(), _world_path(CURRENT_WORLD))
    except Exception:
        SYSTEM.observation_points = previous
        WS.system.observation_points = previous
        raise
    return {"ok": True, "points": [dict(p) for p in points]}


def _occluders(observer, target, distance, states, radii, host):
    """Finite-sphere central occultation; excludes the host below our feet."""
    direction = (target - observer) / distance
    hits = []
    for name, other in states.items():
        if name == host:
            continue
        delta = np.asarray(other, dtype=float) - observer
        along = float(np.dot(delta, direction))
        if along <= 0.0 or along >= distance - radii.get(name, 0.0):
            continue
        impact = float(np.linalg.norm(delta - along * direction))
        if impact < radii.get(name, 0.0):
            hits.append(name)
    return hits


def api_get_observation(query):
    name = (query.get("name") or [None])[0]
    point = _observation_or_404(name)
    snap = WS.state_at(None)                # no clock movement, no prediction
    b = SYSTEM.bodies[point["body"]]
    sb = dict(snap["bodies"][b.name], radius_m=b.radius_m)
    frame = local_frame(sb, snap["spins"][b.name], point)
    # A one-centimetre offset prevents self-intersection without becoming an
    # invented altitude input. The named point itself remains only lat/lon.
    obs = frame["surface_m"] + frame["up"] * 0.01
    states = {n: np.asarray(v["p"], dtype=float) for n, v in snap["bodies"].items()}
    tail_states = {n: (np.asarray(v["p"], dtype=float),
                       np.asarray(v["v"], dtype=float))
                   for n, v in snap["bodies"].items()}
    radii = {n: (snap["stars"].get(n, {}).get("radius_m", SYSTEM.bodies[n].radius_m))
             for n in states}
    result, illumination, direct = [], {"total": 0.0}, {"total": 0.0}
    meteor_showers = []
    atm = b.extra.get("atmosphere")
    optics = SphericalAtmosphere(b.radius_m, atm) if atm is not None else None
    east, north, up = frame["east"], frame["north"], frame["up"]
    for other in SYSTEM.bodies.values():
        if other.name == b.name:
            continue
        delta = states[other.name] - obs
        distance = float(np.linalg.norm(delta))
        if distance <= 0.0:
            continue
        direction = delta / distance
        enu = np.array([np.dot(direction, east), np.dot(direction, north), np.dot(direction, up)])
        occult = _occluders(obs, states[other.name], distance, states, radii, b.name)
        radius = radii[other.name]
        angular = math.asin(min(1.0, radius / distance)) if radius > 0 else 0.0
        flux = None
        if other.kind == STAR:
            lum = snap["luminosity_w"][other.name]
            flux = float(lum / (4*np.pi*distance**2))
            illumination[other.name] = flux
            illumination["total"] += flux
            beam = max(0.0, float(np.dot(direction, up))) if not occult else 0.0
            if optics is not None:
                transmission = optics.transmittance(frame["up"] * (b.radius_m + 0.01), direction)
                beam *= float(np.mean(transmission))
            direct[other.name] = beam * flux
            direct["total"] += beam * flux
        comet_state = None
        if other.kind == COMET:
            from o2xygen.comet import tail_activity_state
            comet_state = tail_activity_state(
                other, tail_states, SYSTEM.stars(), snap["luminosity_w"],
                observer_position=obs,
                current_mass_kg=snap["bodies"][other.name]["m"],
                spin=snap["spins"][other.name])
            from o2xygen.meteor import meteor_shower_state
            shower = meteor_shower_state(
                other, b, tail_states, SYSTEM.stars(), obs,
                (east, north, up), snap["spins"][b.name],
                snap["t_days"] * DAY, has_atmosphere=atm is not None)
            if shower["enabled"]:
                shower["comet"] = other.name
                radiant_angles = enu_angles(shower["radiant_enu"])
                shower["radiant_altitude_deg"] = radiant_angles["altitude_deg"]
                shower["radiant_azimuth_deg"] = radiant_angles["azimuth_deg"]
                meteor_showers.append(shower)
        angles = enu_angles(enu)
        result.append({
            "name": other.name, "kind": other.kind,
            "position_m": states[other.name].tolist(),
            "velocity_mps": snap["bodies"][other.name]["v"],
            "direction_world": direction.tolist(), "direction_enu": enu.tolist(),
            "distance_m": distance, "angular_radius_rad": angular,
            "above_horizon": bool(enu[2] >= 0.0), "occluded_by": occult,
            "illumination_wm2": flux,
            "teff_k": snap["stars"].get(other.name, {}).get("teff_k"),
            "spectrum_rgb": spectrum_rgb(snap["stars"][other.name]["teff_k"])
                if other.kind == STAR else [1.0, 1.0, 1.0],
            **angles,
            **({"comet": comet_state} if comet_state is not None else {}),
        })
    t_eq = equilibrium_temperature(illumination["total"], albedo=b.albedo,
                                   regime="fast_rotator")
    local = equilibrium_temperature(direct["total"], albedo=b.albedo,
                                    regime="substellar")
    greenhouse = (1.0 + 0.75*atm["infrared_optical_depth"]) ** 0.25 if atm else 1.0
    sky = _sky_payload(obs, snap["t_days"]*DAY, b.name)
    return {
        "point": dict(point), "t_days": snap["t_days"],
        "observer": {k: v.tolist() if isinstance(v, np.ndarray) else v
                     for k, v in frame.items() if k != "point"},
        "position_m": obs.tolist(), "bodies": result,
        "atmosphere": atm, "illumination": illumination,
        "surface_irradiance_wm2": direct,
        "temperature": {"equilibrium_k": t_eq, "local_dayside_k": local,
                        "reference_surface_k": atm["surface_temperature_k"] if atm else None,
                        "estimated_surface_k": local * greenhouse},
        "sky": sky,
        "meteor_showers": meteor_showers,
    }


# ------------------------------------------------------- atmosphere cache ---
_ATMOSPHERE_JOBS = {}
_ATMOSPHERE_LOCK = threading.Lock()


def _atmosphere_input(body_name):
    b = SYSTEM.bodies.get(body_name)
    if b is None or b.kind != BODY:
        raise HttpError(404, f"no ordinary non-stellar body '{body_name}'")
    atm = b.extra.get("atmosphere")
    if atm is None:
        raise HttpError(404, f"body '{body_name}' has no atmosphere")
    return b, normalize_atmosphere(atm)


def _atmosphere_json(model):
    return {"ready": True, "format": model["format"], "version": model["version"],
            "fingerprint": model["fingerprint"],
            "mu": model["mu"].tolist(), "height_m": model["height_m"].tolist(),
            "tau": model["tau"].tolist(), "sun_cos": model["sun_cos"].tolist(),
            "view_cos": model["view_cos"].tolist(), "multiple": model["multiple"].tolist(),
            "approximation": "RGB球壳；一阶完整相函数；2–4阶Monte-Carlo传输并对相对方位平均"}


def api_atmosphere_start(body):
    name = _body_str(body, "body", required=True)
    b, atm = _atmosphere_input(name)
    key = optics_key(b.radius_m, atm)
    with _ATMOSPHERE_LOCK:
        job = _ATMOSPHERE_JOBS.get(key)
        if job is not None:
            if job.get("error"):
                return {"ready": False, "status": "error", "error": job["error"]}
            if job.get("model") is not None:
                return _atmosphere_json(job["model"])
            return {"ready": False, "status": "running", "fingerprint": key}
        job = {"model": None, "error": None}
        _ATMOSPHERE_JOBS[key] = job
    cache_dir = _world_path(CURRENT_WORLD).parent / "atmosphere"
    def work():
        try:
            # Derived cache is isolated by the input hash. A world switch or
            # edit can never make an old model authoritative for new inputs.
            model = load_or_build_atmosphere(cache_dir, b.radius_m, atm)
        except Exception as e:
            job["error"] = str(e)
            log.exception("atmospheric precomputation failed")
        else:
            job["model"] = model
    threading.Thread(target=work, daemon=True, name=f"atmosphere-{key[:8]}").start()
    return {"ready": False, "status": "running", "fingerprint": key}


def api_atmosphere_status(query):
    name = (query.get("body") or [None])[0]
    b, atm = _atmosphere_input(name)
    key = optics_key(b.radius_m, atm)
    job = _ATMOSPHERE_JOBS.get(key)
    if job is None:
        return {"ready": False, "status": "not_started", "fingerprint": key}
    if job.get("error"):
        return {"ready": False, "status": "error", "error": job["error"]}
    if job.get("model") is not None:
        return _atmosphere_json(job["model"])
    return {"ready": False, "status": "running", "fingerprint": key}


# ---------------------------------------------------------------- router ----
# ------------------------------------------------------------- SSE stream ---
# Server-driven rendering (ADR-0021): the server is the ONLY computer. The
# client integrates nothing - it draws what this stream emits.
#   event: pose    ~60 Hz, only while the sim clock moves (idle = silent)
#   comment ": hb" every 5 s, liveness + proxy keep-alive
# Trails are client-side history of these poses; the server never integrates
# backward for display and emits no trail channel (ADR-0034).
# Meta (elements, star props) stays on the classic 800 ms /api/state poll -
# it was never the problem.
POSE_INTERVAL_S = 1.0 / 60.0
HEARTBEAT_S = 5.0


def _sse_frame(event: str, payload: dict) -> bytes:
    return (f"event: {event}\ndata: "
            + json.dumps(payload, ensure_ascii=False, allow_nan=False,
                         separators=(",", ":"))
            + "\n\n").encode("utf-8")


def _sse_loop(h: "Handler") -> None:
    """Emit pose frames until the client goes away. Runs on the
    connection's own thread (ThreadingHTTPServer). Reads the global WS every
    tick, so world switches / cancel-rollbacks re-anchor automatically."""
    last_pose_t = None
    last_generation = None
    last_hb = time.monotonic()
    while True:
        now = time.monotonic()
        pose = None
        try:
            ws = WS
            t_s = None
            if ws is not None:
                with ws.lock:                    # microsecond hold: array copy
                    t_s = ws.sim.t_s
                    generation = getattr(ws, "_generation", 0)
                    if t_s != last_pose_t or generation != last_generation:
                        ps = ws.sim.sim.particles
                        pose = {"t_days": t_s / DAY,
                                "generation": generation,
                                "p": {n: [float(ps[i].x), float(ps[i].y), float(ps[i].z)]
                                      for n, i in ws.sim._index.items()}}
                if pose is not None:
                    h.wfile.write(_sse_frame("pose", pose))
                    last_pose_t = t_s
                    last_generation = generation
            if now - last_hb >= HEARTBEAT_S:
                h.wfile.write(b": hb\n\n")
                last_hb = now
            h.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError,
                OSError):
            return                                # client went away
        except Exception:
            log.error("SSE emitter error\n%s", traceback.format_exc())
            return
        time.sleep(POSE_INTERVAL_S)


def _route_api(method: str, segs: list[str], query: dict, body: dict):
    """Dispatch one /api request -> (payload, status). Raises HttpError."""
    tail = segs[1:]                                   # after "api"
    if method == "GET" and tail == ["system"]:
        return api_get_system(), 200
    if method == "GET" and tail == ["state"]:
        return api_get_state(query), 200
    if len(tail) >= 2 and tail[0] == "body":
        name = tail[1]
        if method == "GET" and len(tail) == 2:
            return api_get_body(name, query), 200
        if method == "POST" and len(tail) == 3 and tail[2] == "structure":
            return api_structure(name, body), 200
        if method == "POST" and len(tail) == 3 and tail[2] == "temperature":
            return api_temperature(name, body), 200
        if method == "POST" and len(tail) == 3 and tail[2] == "edit":
            return api_body_edit(body), 200
        if method == "POST" and len(tail) == 3 and tail[2] == "delete":
            return api_body_delete(body), 200
        if method == "POST" and len(tail) == 3 and tail[2] == "preview":
            return api_body_preview(body), 200
    if tail[:1] == ["star"]:
        if method == "GET" and tail == ["star", "status"]:
            return api_star_status(), 200
        if method == "GET" and tail == ["star", "ensure"]:
            _grid_getter()
            return api_star_status(), 200
        if method == "POST" and tail == ["star", "estimate"]:
            return api_star_estimate(body)
    if method == "POST" and tail == ["star", "preview"]:
        return api_star_preview(body), 200
    if method == "POST" and tail == ["star", "edit"]:
        return api_star_edit(body), 200
    if method == "POST" and tail == ["pipeline"]:
        return api_pipeline(body), 200
    if method == "POST" and tail == ["add_body", "preview"]:
        return api_add_body_preview(body), 200
    if method == "POST" and tail == ["add_body"]:
        return api_add_body(body), 200
    if tail[:1] == ["evolve"]:
        if method == "POST" and tail == ["evolve", "start"]:
            return api_evolve_start(body), 200
        if method == "POST" and tail == ["evolve", "pause"]:
            return api_evolve_pause(), 200
        if method == "POST" and tail == ["evolve", "resume"]:
            return api_evolve_resume(), 200
        if method == "POST" and tail == ["evolve", "cancel"]:
            return api_evolve_cancel(), 200
        if method == "POST" and tail == ["evolve", "speed"]:
            return api_evolve_speed(body), 200
        if method == "GET" and tail == ["evolve", "status"]:
            return api_evolve_status(), 200
    if method == "GET" and tail == ["debug", "metrics"]:
        return api_debug_metrics(), 200
    if method == "GET" and tail == ["worlds"]:
        return api_list_worlds(), 200
    if method == "POST" and tail == ["world", "load"]:
        return api_world_load(body), 200
    if method == "POST" and tail == ["world", "save"]:
        return api_world_save(body), 200
    if method == "POST" and tail == ["world", "align"]:
        return api_world_align(body), 200
    if method == "GET" and tail == ["astroframe"]:
        return api_get_astroframe(), 200
    if method == "POST" and tail == ["astroframe"]:
        return api_save_astroframe(body), 200
    if method == "GET" and tail == ["sky"]:
        return api_get_sky(query), 200
    if method == "GET" and tail == ["observations"]:
        return api_list_observations(), 200
    if method == "POST" and tail == ["observations"]:
        return api_save_observation(body), 200
    if method == "POST" and tail == ["observations", "delete"]:
        return api_delete_observation(body), 200
    if method == "GET" and tail == ["observation"]:
        return api_get_observation(query), 200
    if method == "POST" and tail == ["atmosphere"]:
        return api_atmosphere_start(body), 200
    if method == "GET" and tail == ["atmosphere", "defaults"]:
        return {"atmosphere": default_atmosphere()}, 200
    if method == "GET" and tail == ["atmosphere"]:
        return api_atmosphere_status(query), 200
    raise HttpError(404, "not found")


def _read_only_post(tail: list[str]) -> bool:
    if tail in (["pipeline"], ["star", "estimate"], ["star", "preview"],
                ["add_body", "preview"], ["atmosphere"]):
        return True
    return (len(tail) == 3 and tail[0] == "body"
            and tail[2] in ("structure", "temperature", "preview"))


def _read_lease_post(tail: list[str]) -> bool:
    # Job._ctl already serializes these controls. They must not wait behind a
    # long temperature query that deliberately released Workspace.lock.
    return (_read_only_post(tail) or tail in (
        ["evolve", "pause"], ["evolve", "resume"], ["evolve", "speed"]))


def route_api(method: str, segs: list[str], query: dict, body: dict):
    """Dispatch under a consistent world lease, without serializing readers."""
    tail = segs[1:]
    writing = method == "POST" and not _read_lease_post(tail)
    lease = _STATE_GATE.write() if writing else _STATE_GATE.read()
    with lease:
        return _route_api(method, segs, query, body)


# ------------------------------------------------------------ HTTP layer ----
_MIME_OVERRIDES = {
    ".html": "text/html; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",      # ES modules need a JS type
    ".mjs": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".png": "image/png",
    ".svg": "image/svg+xml",
    ".webm": "video/webm",
    ".ico": "image/x-icon",
}


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"                 # keep-alive for the polling UI
    server_version = f"O2xygen/{VERSION}"

    def log_message(self, fmt, *args):            # uvicorn-quiet, not silent
        log.debug("%s - %s", self.address_string(), fmt % args)

    @staticmethod
    def _valid_host_header(host: str | None) -> bool:
        # Missing Host is tolerated for direct HTTP/1.0/test clients. Browsers
        # always send it, so DNS-rebinding requests cannot evade this check.
        if host is None:
            return True
        try:
            parsed = urlsplit("http://" + host.strip())
            if (parsed.username is not None or parsed.password is not None
                    or parsed.path not in ("", "/") or parsed.query
                    or parsed.fragment or parsed.port is not None
                    and not 0 < parsed.port < 65536):
                return False
            return (parsed.hostname or "").lower() in (
                "127.0.0.1", "localhost", "::1")
        except ValueError:
            return False

    @staticmethod
    def _same_origin(origin: str, host: str | None) -> bool:
        if host is None:
            return False
        try:
            expected = urlsplit("http://" + host.strip())
            actual = urlsplit(origin)
            if (actual.scheme != "http" or actual.username is not None
                    or actual.password is not None or actual.path not in ("", "/")
                    or actual.query or actual.fragment):
                return False
            expected_port = expected.port or 80
            actual_port = actual.port or 80
            return ((actual.hostname or "").lower()
                    == (expected.hostname or "").lower()
                    and actual_port == expected_port)
        except ValueError:
            return False

    def _check_request_security(self, method: str, segs: list[str]) -> None:
        hosts = self.headers.get_all("Host") or []
        if len(hosts) > 1 or not self._valid_host_header(self.headers.get("Host")):
            self.close_connection = True
            raise HttpError(403, "Host must identify the loopback server")
        writing = method == "POST" and not _read_only_post(segs[1:])
        origins = self.headers.get_all("Origin") or []
        if writing and origins:
            if (len(origins) != 1 or
                    not self._same_origin(origins[0], self.headers.get("Host"))):
                self.close_connection = True
                raise HttpError(403, "cross-origin mutations are not allowed")

    # -- response helpers --
    def _send_bytes(self, data: bytes, status: int, content_type: str):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        # No-build ES modules and live API responses must never come from
        # different revisions after a server restart. A cached pre-0.4.3
        # scene3d.js combined with a pending zero-radius catalog locks Astraia
        # to the 1e6 m placeholder (world radius ~0.00117x). Always re-fetch.
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(data)

    def _send_json(self, obj, status: int = 200):
        # compact separators, matching the old FastAPI byte shape (and ~15%
        # smaller dense temperature payloads)
        data = json.dumps(obj, ensure_ascii=False, allow_nan=False,
                          separators=(",", ":")).encode("utf-8")
        self._send_bytes(data, status, "application/json; charset=utf-8")

    # -- request handling --
    MAX_JSON_BODY_BYTES = 1024 * 1024

    def _read_json_body(self) -> dict:
        lengths = self.headers.get_all("Content-Length") or []
        if len(lengths) > 1:
            raise HttpError(400, "multiple Content-Length headers are not allowed")
        if self.headers.get("Transfer-Encoding"):
            raise HttpError(400, "transfer-encoded request bodies are not supported")
        try:
            length = int(lengths[0]) if lengths else 0
        except (TypeError, ValueError):
            raise HttpError(400, "Content-Length must be an integer")
        if length < 0:
            raise HttpError(400, "Content-Length must be nonnegative")
        if length > self.MAX_JSON_BODY_BYTES:
            raise HttpError(413, "request body is too large")
        if length == 0:
            return {}
        raw = self.rfile.read(length)
        if len(raw) != length:
            raise HttpError(400, "truncated request body")
        if not raw.strip():
            return {}
        try:
            data = json.loads(raw.decode("utf-8-sig"))   # tolerate a stray BOM
        except (UnicodeDecodeError, json.JSONDecodeError):
            raise HttpError(400, "request body must be valid JSON")
        if not isinstance(data, dict):
            raise HttpError(400, "request body must be a JSON object")
        return data

    def _serve_static(self, path: str):
        rel = path.lstrip("/")
        if rel == "" or rel.endswith("/"):
            rel += "index.html"
        target = (WEB_DIR / rel).resolve()
        if WEB_DIR.resolve() not in target.parents and target != WEB_DIR.resolve():
            raise HttpError(404, "not found")     # ../ escape attempt
        if not target.is_file():
            raise HttpError(404, "not found")
        ctype = _MIME_OVERRIDES.get(target.suffix.lower())
        if ctype is None:
            ctype = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
        self._send_bytes(target.read_bytes(), 200, ctype)

    def _serve_sse(self):
        """GET /api/stream: server-sent events, the render pipeline
        (ADR-0021). No Content-Length: the body is 'until disconnect'."""
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("X-Accel-Buffering", "no")     # defeat proxy buffering
        self.end_headers()
        self.close_connection = True
        try:
            self.request.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        except OSError:
            pass
        _sse_loop(self)

    def _dispatch(self, method: str):
        try:
            u = urlsplit(self.path)
            path = unquote(u.path)
            segs = [s for s in path.split("/") if s != ""]
            self._check_request_security(method, segs)
            if method == "GET" and path == "/api/stream":
                self._serve_sse()                   # never returns normally
                return
            if path.startswith("/api/"):
                query = parse_qs(u.query)
                try:
                    body = self._read_json_body() if method == "POST" else {}
                except HttpError:
                    # Do not interpret unread/truncated body bytes as another
                    # request on this keep-alive connection.
                    self.close_connection = True
                    raise
                payload, status = route_api(method, segs, query, body)
                self._send_json(payload, status)
            elif method in ("GET", "HEAD"):
                self._serve_static(path)
            else:
                raise HttpError(404, "not found")
        except HttpError as e:
            self._send_json({"detail": e.detail}, e.status)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass                                    # client went away mid-poll
        except Exception:
            log.error("unhandled error in %s %s\n%s", method, self.path,
                      traceback.format_exc())
            try:
                self._send_json({"detail": "Internal Server Error"}, 500)
            except Exception:
                pass

    def do_GET(self):
        self._dispatch("GET")

    def do_HEAD(self):
        self._dispatch("HEAD")

    def do_POST(self):
        self._dispatch("POST")


class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = False

    def server_bind(self):
        # Windows SO_REUSEADDR permits two live sockets on the same port, so
        # an old and a new O₂xygen could nondeterministically answer requests.
        # Exclusive address use makes a second launch fail immediately.
        if os.name == "nt" and hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()

    def handle_error(self, request, client_address):
        # Browsers abort keep-alive connections all the time (tab close,
        # reload, poll cancellation) - socketserver would otherwise dump a
        # ConnectionAbortedError traceback per abort into stderr
        log.debug("connection from %s dropped", client_address)


def serve_with_interrupt_prompt(server):
    """Ctrl+C -> explicit [Y/n]; Y/blank exits, N resumes serving.

    Python owns the prompt rather than relying on cmd.exe's implementation-
    specific "Terminate batch job?" behavior.  A second Ctrl+C or EOF while
    reading the answer exits too, so the terminal can never become trapped.
    """
    while True:
        try:
            server.serve_forever()
            return
        except KeyboardInterrupt:
            try:
                answer = input("\n是否终止运行？ [Y/n] ")
            except (KeyboardInterrupt, EOFError):
                return
            if answer.strip().lower() in ("", "y", "yes"):
                return
            print("继续运行。按 Ctrl+C 可再次停止。", flush=True)


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    server = Server(("127.0.0.1", 8501), Handler)
    print(f"O2xygen {VERSION} serving on http://127.0.0.1:8501", flush=True)
    try:
        serve_with_interrupt_prompt(server)
    finally:
        server.server_close()
