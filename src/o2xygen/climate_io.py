"""Immutable forcing segments and small NPZ diagnostics for climate runs."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np

from .constants import DAY


def write_forcing_segment(path: str | Path, start_step: int, dt_s: float,
                          frames: list[dict]) -> dict:
    """Atomically write one native-step-indexed, immutable forcing segment.

    Each frame contains t_s and stars:[{mu,flux_wm2,sw1_fraction}]. The
    first frame is exactly start_step*dt_s; all later records are contiguous.
    """
    if start_step < 0 or not np.isfinite(dt_s) or dt_s <= 0:
        raise ValueError("invalid forcing start step/timestep")
    if not frames:
        raise ValueError("empty forcing segment")
    if not isinstance(frames[0]["stars"], list) or not frames[0]["stars"]:
        raise ValueError("forcing requires at least one star")
    nstars = len(frames[0]["stars"])
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    with tmp.open("w", encoding="ascii", newline="\n") as f:
        f.write(f"#O2XYGEN_FORCING_V1 {frames[0]['grid']['nlat']} "
                f"{frames[0]['grid']['nlon']} {nstars} {int(start_step)}\n")
        for i, frame in enumerate(frames):
            expected = (start_step + i) * dt_s
            if abs(frame["t_s"] - expected) > max(1e-6, dt_s*1e-8):
                raise ValueError(f"forcing time gap at record {i}: "
                                 f"{frame['t_s']} != {expected}")
            if len(frame["stars"]) != nstars:
                raise ValueError("stellar source count changed within a segment")
            values = [frame["t_s"]]
            for star in frame["stars"]:
                mu = np.asarray(star["mu"], dtype=float)
                if mu.size != frame["grid"]["nlat"] * frame["grid"]["nlon"]:
                    raise ValueError("forcing grid size mismatch")
                if not np.all(np.isfinite(mu)) or not np.all(np.isfinite(star["flux_wm2"])):
                    raise ValueError("non-finite forcing value")
                values.extend(mu.tolist())
                values.extend([float(star["flux_wm2"]),
                               float(star["sw1_fraction"])])
            f.write(" ".join(f"{x:.10e}" for x in values) + "\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return {"path": str(path), "start_step": int(start_step),
            "count": len(frames), "dt_s": float(dt_s), "sha256": digest}


def read_climate_npz(path: str | Path) -> dict:
    """Read native pyburn NPZ without requiring ExoPlaSim on the API host."""
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k].copy() for k in z.files}


def area_mean(field, grid) -> float:
    a = np.asarray(field, dtype=float)
    weights = np.asarray(grid["gaussian_weights"], dtype=float)
    if a.ndim != 2 or a.shape[-2] != len(weights):
        raise ValueError("area_mean expects one native latitude/longitude field")
    return float(np.sum(a * weights[:, None], axis=(-2, -1))
                 / (2.0 * grid["nlon"]))


def snapshot_summary(data: dict, grid: dict) -> dict:
    """Area-weighted diagnostics, explicitly preserving model resolution."""
    lat = np.asarray(data["lat"], dtype=float)
    lon = np.asarray(data["lon"], dtype=float)
    if len(lat) != grid["nlat"] or len(lon) != grid["nlon"]:
        raise ValueError("output grid differs from forcing grid")
    ts = np.asarray(data["ts"])[-1]
    ua, va = np.asarray(data["ua"])[-1], np.asarray(data["va"])[-1]
    ntr = np.asarray(data["ntr"])[-1]
    near_u, near_v = ua[-1], va[-1]
    wind = np.hypot(near_u, near_v)
    shear = np.hypot(ua[0]-near_u, va[0]-near_v)
    precip = np.asarray(data["pr"])[-1]
    evaporation_mm_day = None
    if "evap" in data:
        evaporation_mm_day = area_mean(np.asarray(data["evap"])[-1], grid) * DAY * 1000.0
    return {
        "surface_temperature_k": {"mean": area_mean(ts, grid),
            "min": float(ts.min()), "max": float(ts.max())},
        "near_surface_wind_m_s": {"mean": area_mean(wind, grid),
            "max": float(wind.max())},
        "tropospheric_shear_m_s": {"mean": area_mean(shear, grid),
            "max": float(shear.max())},
        "net_top_radiation_wm2": {"mean": area_mean(ntr, grid),
            "min": float(ntr.min()), "max": float(ntr.max())},
        "precipitation_mm_day": {"mean": area_mean(precip, grid) * DAY * 1000.0,
            "max": float(precip.max()) * DAY * 1000.0},
        "evaporation_mm_day": (None if evaporation_mm_day is None else
            {"mean": evaporation_mm_day}),
    }
