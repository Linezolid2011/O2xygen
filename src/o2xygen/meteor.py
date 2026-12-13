"""Stateless meteoroid streams associated with a comet's osculating orbit.

The stream is an analytic, steady torus-like encounter model: no meteoroid is
added to the N-body simulation and no persistent particle state is created.
Short-lived display events are reproducibly derived from a one-minute window.
"""
from __future__ import annotations

import hashlib
import math

import numpy as np

from .constants import G
from .nbody import rv_to_elements


_DEFAULTS = {
    "meteor_shower_enabled": False,
    "meteor_rate_per_h": 120.0,
    "stream_width_m": 1.0e9,
    "stream_seed": 0,
}
_ZERO3 = [0.0, 0.0, 0.0]
_ORBIT_SAMPLES = 1024
_MAX_EVENTS = 128


def _finite_float(value, name: str) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a number, not a boolean")
    try:
        out = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not math.isfinite(out):
        raise ValueError(f"{name} must be a finite number")
    return out


def normalize_meteoroid_config(data) -> dict:
    """Return a validated, independent meteor-stream configuration.

    Missing fields deliberately retain their legacy defaults.  In particular,
    old comet configurations without any meteor fields are simply disabled.
    """
    if data is None:
        data = {}
    if not isinstance(data, dict):
        raise ValueError("meteoroid configuration must be an object")

    enabled = data.get("meteor_shower_enabled", _DEFAULTS["meteor_shower_enabled"])
    if not isinstance(enabled, (bool, np.bool_)):
        raise ValueError("meteor_shower_enabled must be a boolean")

    rate = _finite_float(
        data.get("meteor_rate_per_h", _DEFAULTS["meteor_rate_per_h"]),
        "meteor_rate_per_h",
    )
    if not 0.0 <= rate <= 100_000.0:
        raise ValueError("meteor_rate_per_h must be within 0..100000")
    width = _finite_float(
        data.get("stream_width_m", _DEFAULTS["stream_width_m"]), "stream_width_m"
    )
    if width <= 0.0:
        raise ValueError("stream_width_m must be positive")

    seed = data.get("stream_seed", _DEFAULTS["stream_seed"])
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)):
        raise ValueError("stream_seed must be an integer within 0..2^31-1")
    seed = int(seed)
    if not 0 <= seed <= 2**31 - 1:
        raise ValueError("stream_seed must be an integer within 0..2^31-1")

    return {
        "meteor_shower_enabled": bool(enabled),
        "meteor_rate_per_h": float(rate),
        "stream_width_m": float(width),
        "stream_seed": seed,
    }


def _state(state, name: str) -> tuple[np.ndarray, np.ndarray]:
    try:
        position = np.asarray(state[0], dtype=float).reshape(3)
        velocity = np.asarray(state[1], dtype=float).reshape(3)
    except (TypeError, ValueError, IndexError) as exc:
        raise ValueError(f"state for {name!r} must be a (position, velocity) pair") from exc
    if not np.all(np.isfinite(position)) or not np.all(np.isfinite(velocity)):
        raise ValueError(f"state for {name!r} must be finite")
    return position, velocity


def _basis(observer_basis) -> np.ndarray:
    try:
        basis = np.asarray(observer_basis, dtype=float).reshape(3, 3)
    except (TypeError, ValueError) as exc:
        raise ValueError("observer_basis must contain east, north and up vectors") from exc
    if not np.all(np.isfinite(basis)):
        raise ValueError("observer_basis must be finite")
    return basis


def _disabled(config: dict, t_s: float, reference_star=None) -> dict:
    return {
        "enabled": False,
        "model": "osculating_meteoroid_stream_v1",
        "reference_star": reference_star,
        "distance_m": None,
        "stream_width_m": config["stream_width_m"],
        "rate_per_h": 0.0,
        "entry_speed_m_s": 0.0,
        "radiant_world": _ZERO3.copy(),
        "radiant_enu": _ZERO3.copy(),
        "encounter": False,
        "active": False,
        "window_start_s": int(math.floor(float(t_s) / 60.0) * 60),
        "window_duration_s": 60,
        "events": [],
    }


def _sample_orbit(elements, mu: float) -> tuple[np.ndarray, np.ndarray]:
    """Sample the complete instantaneous ellipse in eccentric anomaly."""
    a = float(elements.a_m)
    e = float(elements.e)
    anomaly = np.linspace(0.0, 2.0 * np.pi, _ORBIT_SAMPLES, endpoint=False)
    cos_e = np.cos(anomaly)
    sin_e = np.sin(anomaly)
    radius = a * (1.0 - e * cos_e)
    root = math.sqrt(1.0 - e * e)
    pqw_p = np.column_stack((a * (cos_e - e), a * root * sin_e, np.zeros_like(a * cos_e)))
    scale = math.sqrt(mu * a)
    pqw_v = np.column_stack((-scale * sin_e / radius,
                             scale * root * cos_e / radius,
                             np.zeros_like(radius)))

    ci, si = math.cos(elements.inc), math.sin(elements.inc)
    co, so = math.cos(elements.raan), math.sin(elements.raan)
    cw, sw = math.cos(elements.argp), math.sin(elements.argp)
    rotation = np.array([
        [co * cw - so * sw * ci, -co * sw - so * cw * ci, so * si],
        [so * cw + co * sw * ci, -so * sw + co * cw * ci, -co * si],
        [sw * si, cw * si, ci],
    ])
    return pqw_p @ rotation.T, pqw_v @ rotation.T


def _orbit_state_at_eccentric(elements, mu: float, anomaly: float):
    a = float(elements.a_m)
    e = float(elements.e)
    cos_e, sin_e = math.cos(anomaly), math.sin(anomaly)
    radius = a * (1.0 - e * cos_e)
    root = math.sqrt(1.0 - e * e)
    pqw_p = np.array([a * (cos_e - e), a * root * sin_e, 0.0])
    scale = math.sqrt(mu * a)
    pqw_v = np.array([-scale * sin_e / radius,
                      scale * root * cos_e / radius, 0.0])
    ci, si = math.cos(elements.inc), math.sin(elements.inc)
    co, so = math.cos(elements.raan), math.sin(elements.raan)
    cw, sw = math.cos(elements.argp), math.sin(elements.argp)
    rotation = np.array([
        [co * cw - so * sw * ci, -co * sw - so * cw * ci, so * si],
        [so * cw + co * sw * ci, -so * sw + co * cw * ci, -co * si],
        [sw * si, cw * si, ci],
    ])
    return rotation @ pqw_p, rotation @ pqw_v


def _refine_nearest(elements, mu: float, host_relative_p: np.ndarray,
                    nearest: int):
    """Golden-section refinement between adjacent coarse orbit samples."""
    step = 2.0 * np.pi / _ORBIT_SAMPLES
    center = nearest * step
    lo, hi = center - step, center + step
    ratio = (math.sqrt(5.0) - 1.0) / 2.0

    def distance2(anomaly):
        p, _ = _orbit_state_at_eccentric(elements, mu, anomaly)
        return float(np.dot(p - host_relative_p, p - host_relative_p))

    c, d = hi - ratio * (hi - lo), lo + ratio * (hi - lo)
    fc, fd = distance2(c), distance2(d)
    for _ in range(60):
        if fc <= fd:
            hi, d, fd = d, c, fc
            c = hi - ratio * (hi - lo)
            fc = distance2(c)
        else:
            lo, c, fc = c, d, fd
            d = lo + ratio * (hi - lo)
            fd = distance2(d)
    anomaly = 0.5 * (lo + hi)
    p, v = _orbit_state_at_eccentric(elements, mu, anomaly)
    return p, v, math.sqrt(distance2(anomaly))


def _event_seed(comet_name: str, host_name: str, stream_seed: int,
                window_start_s: int) -> int:
    # Length-prefixed UTF-8 avoids ambiguous concatenations of names.  No
    # simulation/world identifier enters the digest, so identical encounters
    # replay identically in separate worlds.
    digest = hashlib.sha256()
    for text in (comet_name, host_name):
        encoded = text.encode("utf-8")
        digest.update(len(encoded).to_bytes(4, "big"))
        digest.update(encoded)
    digest.update(int(stream_seed).to_bytes(4, "big"))
    digest.update(int(window_start_s).to_bytes(8, "big", signed=True))
    return int.from_bytes(digest.digest()[:8], "big")


def _events(comet_name: str, host_name: str, config: dict, rate_per_h: float,
            window_start_s: int, radiant_enu: np.ndarray,
            entry_speed_m_s: float) -> list[dict]:
    seed = _event_seed(comet_name, host_name, config["stream_seed"], window_start_s)
    rng = np.random.default_rng(seed)
    count = min(_MAX_EVENTS, int(rng.poisson(rate_per_h / 60.0)))
    if count == 0:
        return []

    # Construct an orthonormal tangent frame around the radiant.  A meteor's
    # initial sky direction is slightly displaced from the radiant, while its
    # great-circle travel direction is exactly tangent to that start vector.
    reference = np.array([1.0, 0.0, 0.0])
    if abs(float(np.dot(reference, radiant_enu))) > 0.9:
        reference = np.array([0.0, 1.0, 0.0])
    tangent_a = reference - radiant_enu * float(np.dot(reference, radiant_enu))
    tangent_a /= np.linalg.norm(tangent_a)
    tangent_b = np.cross(radiant_enu, tangent_a)

    offsets = np.sort(rng.uniform(0.0, 60.0, count))
    durations = rng.uniform(0.25, 1.3, count)
    angles = rng.uniform(0.03, 0.35, count)
    azimuths = rng.uniform(0.0, 2.0 * np.pi, count)
    brightness = rng.uniform(0.15, 1.0, count)
    # A 100 km-class effective path length converts entry speed to angular
    # speed.  The modest deterministic variation is display diversity, not a
    # second velocity distribution or orbital integration.
    angular_speed = (np.clip(entry_speed_m_s / 100000.0, 0.04, 0.8)
                     * rng.uniform(0.85, 1.15, count))
    out = []
    for i in range(count):
        travel = (math.cos(azimuths[i]) * tangent_a
                  + math.sin(azimuths[i]) * tangent_b)
        start = math.cos(angles[i]) * radiant_enu + math.sin(angles[i]) * travel
        # Renormalize only the start vector; the analytic cross product is
        # orthogonal to machine precision and all values remain finite.
        start /= np.linalg.norm(start)
        travel = np.cross(start, np.cross(travel, start))
        travel /= np.linalg.norm(travel)
        # The projection above changes travel by roundoff only, but guarantees
        # orthogonality even for nearly axis-aligned radiants.
        out.append({
            "start_s": float(offsets[i]),
            "duration_s": float(durations[i]),
            "start_direction_enu": start.tolist(),
            "travel_direction_enu": travel.tolist(),
            "angular_speed_rad_s": float(angular_speed[i]),
            "brightness": float(brightness[i]),
        })
    return out


def meteor_shower_state(comet, host, states, stars, observer_position,
                        observer_basis, host_spin, t_s, has_atmosphere) -> dict:
    """Describe the current analytic meteoroid-stream encounter and events.

    Positions and velocities are world-frame SI values.  The nearest of 1024
    samples on the comet's complete osculating ellipse supplies the stream
    position and velocity; it is an ephemeral geometric query, not a particle.
    """
    config = normalize_meteoroid_config((comet.extra or {}).get("comet"))
    if not config["meteor_shower_enabled"] or not stars:
        return _disabled(config, t_s)

    comet_p, comet_v = _state(states[comet.name], comet.name)
    dominant = None
    for star in stars:
        star_p, star_v = _state(states[star.name], star.name)
        delta = comet_p - star_p
        distance2 = float(np.dot(delta, delta))
        if distance2 <= 0.0:
            continue
        acceleration = G * float(star.mass_kg) / distance2
        if dominant is None or acceleration > dominant[0]:
            dominant = (acceleration, star, star_p, star_v, delta, comet_v - star_v)
    if dominant is None:
        return _disabled(config, t_s)

    _, star, star_p, star_v, relative_p, relative_v = dominant
    mu = G * float(star.mass_kg)
    try:
        elements = rv_to_elements(relative_p, relative_v, mu)
    except (ValueError, FloatingPointError, ZeroDivisionError):
        return _disabled(config, t_s, star.name)
    if (not math.isfinite(elements.a_m) or not math.isfinite(elements.e)
            or elements.a_m <= 0.0 or elements.e >= 1.0 or elements.e < 0.0):
        return _disabled(config, t_s, star.name)

    orbit_p, _ = _sample_orbit(elements, mu)
    host_p, host_v = _state(states[host.name], host.name)
    host_relative_p = host_p - star_p
    distances2 = np.sum((orbit_p - host_relative_p) ** 2, axis=1)
    nearest = int(np.argmin(distances2))
    _, stream_relative_v, distance = _refine_nearest(
        elements, mu, host_relative_p, nearest)
    stream_v = stream_relative_v + star_v

    observer = np.asarray(observer_position, dtype=float).reshape(3)
    if not np.all(np.isfinite(observer)):
        raise ValueError("observer_position must be finite")
    axis = np.asarray(host_spin.get("axis", [0.0, 0.0, 1.0]), dtype=float).reshape(3)
    axis_norm = float(np.linalg.norm(axis))
    spin_rate = float(host_spin.get("rate_rad_s", 0.0))
    if axis_norm > 0.0 and math.isfinite(axis_norm) and math.isfinite(spin_rate):
        omega = axis * (spin_rate / axis_norm)
    else:
        omega = np.zeros(3)
    observer_v = host_v + np.cross(omega, observer - host_p)
    relative_entry_v = stream_v - observer_v
    entry_speed = float(np.linalg.norm(relative_entry_v))
    if not math.isfinite(entry_speed) or entry_speed <= 0.0:
        result = _disabled(config, t_s, star.name)
        result.update({"distance_m": distance, "rate_per_h": 0.0})
        return result

    radiant_world = -relative_entry_v / entry_speed
    radiant_enu = _basis(observer_basis) @ radiant_world
    enu_norm = float(np.linalg.norm(radiant_enu))
    if enu_norm <= 0.0 or not math.isfinite(enu_norm):
        return _disabled(config, t_s, star.name)
    radiant_enu /= enu_norm

    width = config["stream_width_m"]
    rate = config["meteor_rate_per_h"] * math.exp(-0.5 * (distance / width) ** 2)
    encounter = bool(distance <= 3.0 * width and rate > 0.0 and radiant_enu[2] > 0.0)
    active = bool(encounter and has_atmosphere)
    window_start = math.floor(float(t_s) / 60.0) * 60
    events = (_events(comet.name, host.name, config, rate, window_start, radiant_enu,
                      entry_speed) if active else [])
    return {
        "enabled": True,
        "model": "osculating_meteoroid_stream_v1",
        "reference_star": star.name,
        "distance_m": float(distance),
        "stream_width_m": width,
        "rate_per_h": float(rate),
        "entry_speed_m_s": entry_speed,
        "radiant_world": radiant_world.tolist(),
        "radiant_enu": radiant_enu.tolist(),
        "encounter": encounter,
        "active": active,
        "window_start_s": int(window_start),
        "window_duration_s": 60,
        "events": events,
    }
