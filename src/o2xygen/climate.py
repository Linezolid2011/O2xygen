"""Climate-workflow inputs and N-body stellar forcing (no orbital ephemeris).

The .oxygen file owns the small physical/numerical inputs. A climate run owns
its checkpoint. Positions, spin phase and MIST properties are evaluated at each
forcing time and are never folded into a constant configuration fingerprint.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
import hashlib
import json
import math

import numpy as np

from .constants import DAY, G
from .observation import _rotate_about_axis

CLIMATE_FORMAT_VERSION = 1
SUPPORTED_RESOLUTIONS = {"T21": (32, 64), "T42": (64, 128)}


@dataclass(frozen=True)
class ClimateConfig:
    engine: str = "exoplasim"
    resolution: str = "T21"
    layers: int = 10
    timestep_s: float = 1800.0
    surface: str = "aquaplanet"
    pressure_pa: float = 101325.0
    mean_molecular_weight: float = 28.97
    ocean_albedo: float = 0.30
    mldepth_m: float = 50.0
    statistics_bin_s: float = 30.0 * DAY
    statistics_bins: int = 12
    composition: tuple = ()


def default_climate(body) -> ClimateConfig | None:
    """Derive an opt-in aquaplanet configuration from authoritative body data."""
    raw = body.extra.get("climate")
    if not raw or raw.get("enabled") is not True:
        return None
    if body.kind != "body":
        raise ValueError("climate is supported only on non-stellar bodies")
    atmosphere = body.extra.get("atmosphere")
    if not atmosphere:
        raise ValueError("climate requires an atmosphere")
    if atmosphere.get("surface_model", "solid") != "solid":
        raise ValueError("ExoPlaSim aquaplanets need a solid/ocean reference surface")
    resolution = str(raw.get("resolution", "T21")).upper()
    if resolution not in SUPPORTED_RESOLUTIONS:
        raise ValueError("supported climate resolutions are T21 and T42")
    layers = int(raw.get("layers", 10))
    timestep = float(raw.get("timestep_s", 1800.0))
    bin_s = float(raw.get("statistics_bin_s", 30.0 * DAY))
    bins = int(raw.get("statistics_bins", 12))
    if layers not in (5, 10):
        raise ValueError("the first climate workflow supports 5 or 10 layers")
    if timestep <= 0 or timestep > 86400 or bin_s <= 0 or bins < 1:
        raise ValueError("invalid climate timestep/statistics window")
    if raw.get("surface", "aquaplanet") != "aquaplanet":
        raise ValueError("the first climate workflow supports aquaplanet only")
    pressure = float(atmosphere["surface_pressure_pa"])
    mmw = float(atmosphere["mean_molecular_weight"])
    albedo = float(raw.get("ocean_albedo", body.albedo))
    depth = float(raw.get("mixed_layer_depth_m", 50.0))
    if min(pressure, mmw, depth) <= 0 or not 0 <= albedo <= 1:
        raise ValueError("invalid climate pressure/molecular weight/ocean parameters")
    composition = tuple(sorted((str(k), float(v))
                               for k, v in atmosphere.get("composition", {}).items()))
    return ClimateConfig(engine="exoplasim", resolution=resolution, layers=layers,
                         timestep_s=timestep, surface="aquaplanet",
                         pressure_pa=pressure, mean_molecular_weight=mmw,
                         ocean_albedo=albedo, mldepth_m=depth,
                         statistics_bin_s=bin_s, statistics_bins=bins,
                         composition=composition)


def climate_fingerprint(body, config: ClimateConfig) -> str:
    """Hash stable inputs only, not time-varying p/v/spin/MIST outputs."""
    payload = {
        "format": CLIMATE_FORMAT_VERSION,
        "config": asdict(config),
        "mass_kg": float(body.mass_kg),
        "radius_m": float(body.radius_m),
    }
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True,
                     separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def gas_constant(config: ClimateConfig) -> float:
    """Specific gas constant in J/(kg K) for an ideal well-mixed atmosphere."""
    return 8314.46261815324 / config.mean_molecular_weight


def surface_gravity(body) -> float:
    return float(G * body.mass_kg / body.radius_m**2)


def climate_grid(resolution: str) -> dict:
    """Native Gaussian lat/lon grid, ordered north -> south like PlaSim."""
    nlat, nlon = SUPPORTED_RESOLUTIONS[resolution.upper()]
    roots, weights = np.polynomial.legendre.leggauss(nlat)
    sin_lat = roots[::-1].copy()
    weights = weights[::-1].copy()
    return {"nlat": nlat, "nlon": nlon, "sin_lat": sin_lat,
            "gaussian_weights": weights,
            "lat_deg": np.degrees(np.arcsin(sin_lat)),
            "lon_deg": np.arange(nlon, dtype=float) * (360.0 / nlon)}


def _surface_normals(axis, phase_rad, lat_deg, lon_deg) -> np.ndarray:
    """Unit body-fixed normals for a full grid using the tilt-safe ADR frame."""
    axis = np.asarray(axis, dtype=float)
    axis = axis / np.linalg.norm(axis)
    reference = np.array([1.0, 0.0, 0.0]) - axis * axis[0]
    if np.linalg.norm(reference) < 1e-12:
        reference = np.array([0.0, 1.0, 0.0]) - axis * axis[1]
    reference /= np.linalg.norm(reference)
    meridian = _rotate_about_axis(reference, axis, float(phase_rad))
    vertical = np.cross(axis, meridian)
    lat = np.radians(lat_deg)[:, None]
    lon = np.radians(lon_deg)[None, :]
    up = (np.cos(lat)[..., None] * (
            np.cos(lon)[..., None] * meridian
            + np.sin(lon)[..., None] * vertical)
          + np.sin(lat)[..., None] * axis)
    return up.reshape(-1, 3)


def shortwave_fraction(teff_k: float) -> float:
    """Blackbody fraction below 0.75 um, matching ExoPlaSim's two bands."""
    wavelength_um = np.array([0.316, 0.75, 100.0])
    bands = [np.geomspace(wavelength_um[i], wavelength_um[i+1], 1024)
             for i in range(2)]
    h, c, k = 6.62607015e-34, 299792458.0, 1.380649e-23
    integrals = []
    for lam in bands:
        meters = lam * 1e-6
        spectrum = meters**-5 / np.expm1(h*c/(meters*k*float(teff_k)))
        integrals.append(float(np.trapezoid(spectrum, lam)))
    return integrals[0] / sum(integrals)


def forcing_at(system, snapshot: dict, body_name: str,
               resolution="T21") -> dict:
    """Per-star TOA beam flux and zenith cosine on the native climate grid.

    Every direction is computed from current N-body p and spin. No parent,
    Kepler elements, year, or preferred star is assumed.
    """
    if body_name not in system.bodies:
        raise ValueError(f"unknown climate host {body_name!r}")
    body = system.bodies[body_name]
    grid = climate_grid(resolution)
    spin = snapshot["spins"][body_name]
    up = _surface_normals(spin["axis"], spin["phase_rad"],
                          grid["lat_deg"], grid["lon_deg"])
    center = np.asarray(snapshot["bodies"][body_name]["p"], dtype=float)
    stars = []
    for star in system.stars():
        delta = np.asarray(snapshot["bodies"][star.name]["p"], dtype=float) - center
        distance = float(np.linalg.norm(delta))
        if distance <= 0:
            raise ValueError(f"coincident climate host/star: {star.name}")
        direction = delta / distance
        mu = np.maximum(0.0, up @ direction)
        lum = float(snapshot["luminosity_w"][star.name])
        flux = lum / (4.0 * np.pi * distance**2)
        props = snapshot["stars"].get(star.name, {})
        stars.append({"name": star.name, "flux_wm2": flux,
                      "mu": mu, "teff_k": float(props.get("teff_k", 5772.0)),
                      "sw1_fraction": shortwave_fraction(props.get("teff_k", 5772.0)),
                      "luminosity_w": lum, "distance_m": distance})
    return {"t_s": float(snapshot["t_days"] * DAY), "body": body_name,
            "grid": grid, "stars": stars,
            "total_flux_wm2": float(sum(s["flux_wm2"] for s in stars))}
