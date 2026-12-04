"""World save format (ADR-0016): [worldname].oxygen — JSON, versioned.

A world is a FLAT N-body system. No hierarchy, no moons: bodies are either
stars or non-stars, each with Cartesian initial conditions. Keplerian
elements are a placement tool, never stored.

Schema v4 (v1–v3 remain readable; missing wind/points use empty baselines):
{
  "format": "o2xygen-world",
  "version": 4,
  "name": "...",
  "observations": [{"name", "body", "latitude_deg", "longitude_deg"}],
  # Non-star extra.atmosphere stores spherical exponential-shell optical inputs.
  # Observation points contain no cached Cartesian position or temperature.
  "origin": "<body name> or null",       # metadata only (ADR-0022)
  "wind": {                             # escaped-wind history (ADR-0030)
    "time_s": 0.0, "mass_kg": ...,
    "momentum_kg_m_s": [x,y,z],
    "angular_momentum_kg_m2_s": [x,y,z],
    "first_moment_kg_m": [x,y,z]
  },
  "astro_frame": {                       # fixed heliocentric ICRS placement
    "position_j2000_pc": [x,y,z],
    "epoch_jd_tt": 2451545.0,             # absolute date of world t=0
    "world_to_icrs_quat_wxyz": [w,x,y,z]
  },
  "bodies": [
    {"name", "kind": "star"|"body"|"comet",
     "mass_kg" (non-star only),
     "pos0_m": [x,y,z], "vel0_m": [x,y,z],
     "spin_axis": [x,y,z],               # unit vector, inertial frame
     "spin_rate_rad_s": |omega|,         # angular speed at the epoch
     "spin_phase_rad": phase,            # rotation phase at the epoch
     # star only (MIST inputs, nothing derived):
     "mini_msun": ..., "feh": ..., "age0_gyr": ...,
     # non-star only:
     "radius_m": ..., "albedo": ...,
     # both kinds:
     "extra": {...}}                     # free-form metadata (cmf, ring, atm,
                                         # love_k2, tidal_dt_s, ...); comet
                                         # activity inputs live in extra.comet
  ]
}
Time origin: t = 0 by definition; displays convert seconds to a uniform
calendar (365.25 d/yr, 12 equal months) as "yyyy-mm-dd From origin".
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import tempfile

import numpy as np

from .constants import M_SUN
from .system import System, Body, STAR, BODY, COMET
from .astroframe import normalize_astro_frame
from .wind import WindLedger

FORMAT = "o2xygen-world"
VERSION = 4


def _json_safe(x):
    """Return strict, JSON-safe data and reject non-finite numbers.

    Python's JSON encoder otherwise emits non-standard ``NaN``/``Infinity``
    tokens.  Those values cannot represent a physical save and used to poison
    both the archive and every browser consumer that parsed it.
    """
    if isinstance(x, dict):
        return {str(k): _json_safe(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_json_safe(v) for v in x]
    if isinstance(x, np.ndarray):
        return [_json_safe(v) for v in x.tolist()]
    if isinstance(x, (np.floating, np.integer)):
        x = x.item()
    if isinstance(x, float) and not math.isfinite(x):
        raise ValueError("world data must contain only finite numbers")
    if isinstance(x, (str, int, float, bool)) or x is None:
        return x
    return str(x)


def _finite(value, field: str) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{field} must be a finite number") from exc
    if not math.isfinite(out):
        raise ValueError(f"{field} must be a finite number")
    return out


def _vector(value, field: str) -> np.ndarray:
    try:
        out = np.asarray(value, dtype=float).reshape(3).copy()
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field} must contain exactly three finite numbers") from exc
    if not np.all(np.isfinite(out)):
        raise ValueError(f"{field} must contain exactly three finite numbers")
    return out


def system_to_dict(system: System) -> dict:
    bodies = []
    for b in system.bodies.values():
        if b.kind not in (STAR, BODY, COMET):
            raise ValueError(f"body {b.name!r}: unsupported kind {b.kind!r}")
        if not isinstance(b.name, str) or not b.name.strip():
            raise ValueError("body names must be non-empty strings")
        pos0 = _vector(b.pos0, f"body {b.name!r} pos0_m")
        vel0 = _vector(b.vel0, f"body {b.name!r} vel0_m")
        spin_axis = _vector(b.spin_axis, f"body {b.name!r} spin_axis")
        if np.linalg.norm(spin_axis) <= 0.0:
            raise ValueError(f"body {b.name!r} spin_axis must be nonzero")
        spin_rate = _finite(b.spin_rate_rad_s, f"body {b.name!r} spin_rate_rad_s")
        if spin_rate < 0.0:
            raise ValueError(f"body {b.name!r} spin_rate_rad_s must be nonnegative")
        # stars: the save stores the INITIAL mass (MIST seed), never the
        # wind-evolved current mass
        mass = b.extra.get("mini_msun", b.mass_kg / M_SUN) * M_SUN \
            if b.kind == STAR else _finite(b.mass_kg, f"body {b.name!r} mass_kg")
        if mass <= 0.0:
            raise ValueError(f"body {b.name!r} mass_kg must be positive")
        radius = _finite(b.radius_m, f"body {b.name!r} radius_m")
        if radius < 0.0:
            raise ValueError(f"body {b.name!r} radius_m must be nonnegative")
        d = {
            "name": b.name,
            "kind": b.kind,
            "mass_kg": float(mass),
            "pos0_m": pos0.tolist(),
            "vel0_m": vel0.tolist(),
            "radius_m": radius,
            # spin state is authoritative; rotation_period_s is only a
            # derived display value and is deliberately NOT saved
            "spin_axis": spin_axis.tolist(),
            "spin_rate_rad_s": spin_rate,
            "spin_phase_rad": _finite(b.spin_phase_rad,
                                      f"body {b.name!r} spin_phase_rad"),
        }
        if b.kind == STAR:
            # ONLY MIST inputs are persisted. Current mass/radius/luminosity/
            # Teff are runtime outputs and must never become a second truth.
            d.pop("mass_kg", None)
            d.pop("radius_m", None)
            mini = _finite(b.extra.get("mini_msun", b.mass_kg / M_SUN),
                           f"star {b.name!r} mini_msun")
            age0 = _finite(b.extra.get("age0_gyr", 1.0),
                           f"star {b.name!r} age0_gyr")
            if mini <= 0.0 or age0 < 0.0:
                raise ValueError(f"star {b.name!r} needs positive mass and nonnegative age")
            d["mini_msun"] = mini
            d["feh"] = _finite(b.extra.get("feh", 0.0), f"star {b.name!r} feh")
            d["age0_gyr"] = age0
        else:
            albedo = _finite(b.albedo, f"body {b.name!r} albedo")
            if not 0.0 <= albedo <= 1.0:
                raise ValueError(f"body {b.name!r} albedo must be within 0..1")
            d["albedo"] = albedo
        if b.extra:
            # free-form NON-MIST metadata only (tides, rings, atm, notes)
            extra = b.extra
            if b.kind == STAR:
                if "atmosphere" in extra and extra["atmosphere"] is not None:
                    raise ValueError("atmospheres are supported only on non-stellar bodies")
                derived = {"mini_msun", "feh", "age0_gyr", "teff_k",
                           "luminosity_w", "evolution_model", "manual_override",
                           "manual_mass_kg"}
                extra = {k: v for k, v in b.extra.items() if k not in derived}
            else:
                from .atmosphere import normalize_atmosphere
                extra = dict(extra)
                if b.kind == COMET and extra.get("atmosphere") is not None:
                    raise ValueError("comets cannot have atmospheres")
                if extra.get("atmosphere") is None:
                    extra.pop("atmosphere", None)
                else:
                    extra["atmosphere"] = normalize_atmosphere(extra["atmosphere"])
                if "color_rgb" in extra:
                    from .appearance import normalize_color_rgb
                    extra["color_rgb"] = normalize_color_rgb(extra["color_rgb"])
                if b.kind == COMET:
                    from .comet import normalize_comet_config
                    extra["comet"] = normalize_comet_config(
                        extra.get("comet"), mass_kg=b.mass_kg)
            if extra:
                d["extra"] = _json_safe(extra)
            else:
                d.pop("extra", None)
        bodies.append(d)
    from .observation import validate_points
    return {"format": FORMAT, "version": VERSION, "name": system.name,
            "origin": system.origin, "bodies": bodies,
            "observations": validate_points(system.observation_points, system.bodies),
            "wind": system.wind.to_dict(),
            "astro_frame": normalize_astro_frame(system.astro_frame)}


def save_world(system: System, path: str | Path) -> Path:
    """Serialize and atomically replace a world without truncating its backup.

    Serialization happens before touching the destination.  The temporary file
    lives beside it so ``os.replace`` is atomic on the same filesystem; a failed
    write/replace removes only the temporary file and preserves the old save.
    """
    path = Path(path)
    if path.suffix != ".oxygen":
        path = path.with_suffix(".oxygen")
    payload = json.dumps(system_to_dict(system), ensure_ascii=False, indent=2,
                         allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp",
                                     dir=path.parent)
    temporary = Path(temporary)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    except Exception:
        try:
            os.close(fd)
        except OSError:
            pass
        temporary.unlink(missing_ok=True)
        raise
    return path


def dict_to_system(d: dict) -> System:
    d = _json_safe(d)
    if not isinstance(d, dict):
        raise ValueError("world root must be a JSON object")
    if d.get("format") != FORMAT:
        raise ValueError(f"not an o2xygen world (format={d.get('format')!r})")
    try:
        version = int(d.get("version", 0))
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("world version must be an integer") from exc
    if version > VERSION or version < 0:
        raise ValueError(f"world version {version} is outside supported 0..{VERSION}")
    name = d.get("name")
    if not isinstance(name, str) or not name.strip():
        raise ValueError("world name must be a non-empty string")
    bodies = d.get("bodies")
    if not isinstance(bodies, list):
        raise ValueError("world bodies must be a list")
    system = System(name, origin=d.get("origin"))
    system.astro_frame = normalize_astro_frame(d.get("astro_frame"))
    # v1 has no wind field: it starts a new zero-wind conservation baseline.
    system.wind = WindLedger.from_dict(d.get("wind"))
    for bd in bodies:
        if not isinstance(bd, dict):
            raise ValueError("each body must be a JSON object")
        body_name = bd.get("name")
        if not isinstance(body_name, str) or not body_name.strip():
            raise ValueError("body name must be a non-empty string")
        kind = bd.get("kind")
        if kind not in (STAR, BODY, COMET):
            raise ValueError(f"body {body_name!r}: bad kind {kind!r}")
        raw_extra = bd.get("extra") or {}
        if not isinstance(raw_extra, dict):
            raise ValueError(f"body {body_name!r}: extra must be an object")
        # Free-form metadata first; authoritative schema fields always win over
        # stale duplicates inside extra.
        extra = dict(raw_extra)
        pos0 = _vector(bd.get("pos0_m"), f"body {body_name!r} pos0_m")
        vel0 = _vector(bd.get("vel0_m"), f"body {body_name!r} vel0_m")
        spin_axis = _vector(bd.get("spin_axis", [0.0, 0.0, 1.0]),
                            f"body {body_name!r} spin_axis")
        if np.linalg.norm(spin_axis) <= 0.0:
            raise ValueError(f"body {body_name!r} spin_axis must be nonzero")
        spin_rate = bd.get("spin_rate_rad_s")
        if spin_rate is not None:
            spin_rate = _finite(spin_rate, f"body {body_name!r} spin_rate_rad_s")
            if spin_rate < 0.0:
                raise ValueError(f"body {body_name!r} spin_rate must be nonnegative")
        rotation_period = bd.get("rotation_period_s")
        if spin_rate is None and rotation_period is not None:
            rotation_period = _finite(rotation_period,
                                      f"body {body_name!r} rotation_period_s")
            if rotation_period <= 0.0:
                raise ValueError(f"body {body_name!r} rotation period must be positive")
        spin_phase = _finite(bd.get("spin_phase_rad", 0.0),
                             f"body {body_name!r} spin_phase_rad")
        albedo = 0.0
        if kind == STAR:
            extra["feh"] = _finite(bd.get("feh", 0.0), f"star {body_name!r} feh")
            extra["age0_gyr"] = _finite(bd.get("age0_gyr", 1.0),
                                        f"star {body_name!r} age0_gyr")
            legacy_mass = _finite(bd.get("mass_kg", M_SUN),
                                  f"star {body_name!r} legacy mass_kg")
            mini = _finite(bd.get("mini_msun", legacy_mass / M_SUN),
                           f"star {body_name!r} mini_msun")
            if mini <= 0.0 or extra["age0_gyr"] < 0.0:
                raise ValueError(f"star {body_name!r} needs positive mass and nonnegative age")
            extra["mini_msun"] = mini
            mass_kg = mini * M_SUN
            radius_m = 0.0                    # computed lazily from MIST
            luminosity_w = 0.0                # never loaded as a second truth
        else:
            albedo = _finite(bd.get("albedo", 0.0), f"body {body_name!r} albedo")
            mass_kg = _finite(bd.get("mass_kg"), f"body {body_name!r} mass_kg")
            radius_m = _finite(bd.get("radius_m", 0.0),
                               f"body {body_name!r} radius_m")
            if mass_kg <= 0.0 or radius_m < 0.0 or not 0.0 <= albedo <= 1.0:
                raise ValueError(
                    f"body {body_name!r} needs positive mass, nonnegative radius and 0..1 albedo")
            luminosity_w = 0.0
            if kind == COMET and extra.get("atmosphere") is not None:
                raise ValueError(f"comet {body_name!r} cannot have an atmosphere")
            if extra.get("atmosphere") is None:
                extra.pop("atmosphere", None)
            else:
                from .atmosphere import normalize_atmosphere
                extra["atmosphere"] = normalize_atmosphere(extra["atmosphere"])
            if "color_rgb" in extra:
                from .appearance import normalize_color_rgb
                extra["color_rgb"] = normalize_color_rgb(extra["color_rgb"])
            if kind == COMET:
                from .comet import normalize_comet_config
                extra["comet"] = normalize_comet_config(
                    extra.get("comet"), mass_kg=mass_kg)
        system.add(Body(
            body_name, kind, mass_kg=mass_kg, pos0=pos0, vel0=vel0,
            radius_m=radius_m, albedo=albedo,
            rotation_period_s=rotation_period,  # legacy fallback
            spin_axis=spin_axis, spin_rate_rad_s=spin_rate,
            spin_phase_rad=spin_phase, luminosity_w=luminosity_w, extra=extra,
        ))
    from .observation import validate_points
    system.observation_points = validate_points(d.get("observations"), system.bodies)
    return system


def load_world(path: str | Path) -> System:
    path = Path(path)
    if path.suffix != ".oxygen":
        path = path.with_suffix(".oxygen")
    text = path.read_text(encoding="utf-8-sig")
    if not text.strip():
        # A zero-byte/whitespace archive is an intentional empty world, not a
        # JSON syntax failure. The server materializes it as the current schema.
        return dict_to_system({"format": FORMAT, "version": VERSION,
                               "name": path.stem, "bodies": []})
    return dict_to_system(json.loads(text))
