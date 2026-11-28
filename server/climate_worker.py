"""Asynchronous, committed-prefix ExoPlaSim forcing worker.

The evolution thread owns the live workspace and the world's autosave.  This
module never advances an N-body simulation and never holds the workspace lock
while native code is running.  ``EvolutionJob`` only needs to perform three
operations::

    climate = ClimateJob(ws, world_path, body_name, config)
    climate.start()
    seq = climate.after_chunk(ws.state_at(None))  # before the autosave
    world_mod.save_world(snapshot, world_path)   # autosave succeeds
    climate.commit_through(seq)                  # publish the journal prefix

On cancellation, ``rollback()`` discards only snapshots which were not covered
by a successful autosave.  Native forcing is published in immutable segments;
``manifest.json`` is the sole resume cursor for those segments.
"""
from __future__ import annotations

import bisect
import copy
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import threading
import time
import traceback
from collections.abc import Mapping
from typing import Any, Callable
import uuid

import numpy as np

from o2xygen.climate import (
    ClimateConfig,
    climate_fingerprint,
    default_climate,
    forcing_at,
)
from o2xygen.climate_io import write_forcing_segment
from o2xygen.constants import DAY


JOURNAL_FORMAT = "o2xygen-climate-journal"
RUN_FORMAT = "o2xygen-climate-run"
SEGMENT_PROTOCOL = "o2xygen-climate-segment-v1"
RESULT_PROTOCOL = "o2xygen-climate-result-v1"
DEFAULT_SEGMENT_STEPS = 48


class JournalError(RuntimeError):
    """The on-disk journal is incomplete or belongs to another epoch."""


class InsufficientCommitted(RuntimeError):
    """A requested interpolation time is beyond the committed prefix."""


def _json_safe(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    raise TypeError(f"not JSON serialisable: {type(value).__name__}")


def _json_bytes(value: Any) -> bytes:
    return (json.dumps(_json_safe(value), ensure_ascii=False, sort_keys=True,
                       indent=2, allow_nan=False) + "\n").encode("utf-8")


def _atomic_write_bytes(path: str | Path, data: bytes) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}-{uuid.uuid4().hex}")
    try:
        with tmp.open("wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def _atomic_write_json(path: str | Path, value: Any) -> None:
    _atomic_write_bytes(path, _json_bytes(value))


def _atomic_copy(source: str | Path, destination: str | Path) -> None:
    source, destination = Path(source), Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp = destination.with_name(
        f".{destination.name}.tmp-{os.getpid()}-{uuid.uuid4().hex}")
    try:
        with source.open("rb") as src, tmp.open("wb") as dst:
            shutil.copyfileobj(src, dst)
            dst.flush()
            os.fsync(dst.fileno())
        os.replace(tmp, destination)
    finally:
        if tmp.exists():
            tmp.unlink()


def _sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _time_close(a: float, b: float, dt_s: float) -> bool:
    return abs(float(a) - float(b)) <= max(1e-6, abs(dt_s) * 1e-9)


def _snapshot_json(snapshot: Mapping[str, Any]) -> dict:
    if not isinstance(snapshot, Mapping):
        raise TypeError("a climate journal snapshot must be a mapping")
    # A dumps/load round trip both detaches the live workspace payload and
    # guarantees that what arrives in after_chunk is exactly what is persisted.
    return json.loads(json.dumps(_json_safe(snapshot), ensure_ascii=False,
                                 allow_nan=False))


def _snapshot_time(snapshot: Mapping[str, Any]) -> float:
    value = float(snapshot["t_days"]) * DAY
    if not math.isfinite(value):
        raise ValueError("snapshot time must be finite")
    return value


class ForcingJournal:
    """Durable snapshot sequence with a separately committed autosave prefix.

    Snapshot records are append-only JSON Lines in ``journal/snapshots.jsonl``.
    ``journal/state.json`` atomically stores ``committed_seq``.  Appending a
    pending record therefore cannot make it visible to a worker, and committing
    a sequence never rewrites a snapshot.  Seq 0 is the already-persistent
    initial world state and is committed at construction.

    Parameters are keyword-only to make the epoch/dt contract explicit.  When
    ``root`` already contains a journal, ``snapshot0`` is optional and the
    existing journal is resumed after anchor/dt validation.
    """

    def __init__(self, root: str | Path, *, anchor_s: float, dt_s: float,
                 snapshot0: Mapping[str, Any] | None = None):
        self.root = Path(root)
        self.directory = self.root / "journal"
        self.records_path = self.directory / "snapshots.jsonl"
        self.state_path = self.directory / "state.json"
        self.anchor_s = float(anchor_s)
        self.dt_s = float(dt_s)
        if not math.isfinite(self.anchor_s) or not math.isfinite(self.dt_s) \
                or self.dt_s <= 0:
            raise ValueError("invalid climate journal anchor/timestep")
        self._lock = threading.RLock()
        self._offsets: list[int] = []
        self._times: list[float] = []
        self._committed_seq = -1
        self._next_seq = 0
        self.directory.mkdir(parents=True, exist_ok=True)
        if self.state_path.exists():
            self._load()
        else:
            if self.records_path.exists():
                raise JournalError("snapshot records exist without journal state")
            if snapshot0 is None:
                raise ValueError("snapshot0 is required for a new journal")
            self._initialize(snapshot0)

    def _state_dict(self) -> dict:
        return {
            "format": JOURNAL_FORMAT,
            "version": 1,
            "anchor_s": self.anchor_s,
            "dt_s": self.dt_s,
            "committed_seq": self._committed_seq,
            "next_seq": self._next_seq,
        }

    def _save_state_locked(self) -> None:
        _atomic_write_json(self.state_path, self._state_dict())

    def _initialize(self, snapshot0: Mapping[str, Any]) -> None:
        snapshot = _snapshot_json(snapshot0)
        t_s = _snapshot_time(snapshot)
        if not _time_close(t_s, self.anchor_s, self.dt_s):
            raise ValueError(
                f"snapshot0 time {t_s} does not match anchor {self.anchor_s}")
        record = {"seq": 0, "t_s": t_s, "snapshot": snapshot}
        encoded = (json.dumps(record, ensure_ascii=False, sort_keys=True,
                              allow_nan=False, separators=(",", ":")) + "\n"
                   ).encode("utf-8")
        with self.records_path.open("xb") as f:
            self._offsets.append(0)
            f.write(encoded)
            f.flush()
            os.fsync(f.fileno())
        self._times.append(t_s)
        self._committed_seq = 0
        self._next_seq = 1
        self._save_state_locked()

    def _load(self) -> None:
        state = json.loads(self.state_path.read_text(encoding="utf-8"))
        if state.get("format") != JOURNAL_FORMAT or state.get("version") != 1:
            raise JournalError("unsupported climate journal format")
        if not _time_close(float(state["anchor_s"]), self.anchor_s, self.dt_s):
            raise JournalError("climate journal epoch mismatch")
        if not _time_close(float(state["dt_s"]), self.dt_s, self.dt_s):
            raise JournalError("climate journal timestep mismatch")
        committed = int(state["committed_seq"])
        if committed < 0:
            raise JournalError("journal has no committed seq 0")
        offsets: list[int] = []
        times: list[float] = []
        truncate_at: int | None = None
        with self.records_path.open("rb") as f:
            while True:
                offset = f.tell()
                line = f.readline()
                if not line:
                    break
                try:
                    if not line.endswith(b"\n"):
                        raise ValueError("partial trailing journal record")
                    record = json.loads(line)
                    seq = int(record["seq"])
                    if seq != len(times):
                        raise ValueError(
                            f"journal sequence gap: expected {len(times)}, got {seq}")
                    t_s = float(record["t_s"])
                    if not math.isfinite(t_s):
                        raise ValueError("non-finite journal time")
                    if times and t_s <= times[-1]:
                        raise ValueError("journal times are not strictly increasing")
                    if not isinstance(record["snapshot"], dict):
                        raise ValueError("journal snapshot is not an object")
                    if seq == 0 and not _time_close(
                            t_s, self.anchor_s, self.dt_s):
                        raise ValueError("journal seq 0 has the wrong epoch")
                except Exception as exc:
                    # A crash may leave a partial/unindexed pending tail.  It
                    # is safe to truncate only when all committed records have
                    # already been read and validated.
                    if len(times) > committed:
                        truncate_at = offset
                        break
                    raise JournalError(f"committed journal is corrupt: {exc}") from exc
                offsets.append(offset)
                times.append(t_s)
        if len(times) <= committed:
            raise JournalError("committed journal prefix is missing snapshot frames")
        if truncate_at is not None:
            with self.records_path.open("r+b") as f:
                f.truncate(truncate_at)
                f.flush()
                os.fsync(f.fileno())
        self._offsets = offsets
        self._times = times
        self._committed_seq = committed
        # Extra valid records can be left by a crash between append and the
        # state update.  They remain pending and are recovered, not published.
        self._next_seq = len(times)

    @property
    def committed_seq(self) -> int:
        with self._lock:
            return self._committed_seq

    @property
    def next_seq(self) -> int:
        """The sequence number which the next ``after_chunk`` will receive."""
        with self._lock:
            return self._next_seq

    @property
    def latest_seq(self) -> int:
        with self._lock:
            return self._next_seq - 1

    @property
    def pending_seq(self) -> int:
        """First pending sequence, or ``next_seq`` when there is no pending tail."""
        with self._lock:
            return self._committed_seq + 1

    @property
    def committed_t_s(self) -> float:
        with self._lock:
            return self._times[self._committed_seq]

    @property
    def latest_t_s(self) -> float:
        with self._lock:
            return self._times[-1]

    def after_chunk(self, snapshot: Mapping[str, Any]) -> int:
        """Append one real snapshot as pending and return its contiguous seq."""
        snap = _snapshot_json(snapshot)
        t_s = _snapshot_time(snap)
        with self._lock:
            if t_s <= self._times[-1]:
                raise ValueError(
                    f"snapshot time {t_s} must exceed {self._times[-1]}")
            seq = self._next_seq
            record = {"seq": seq, "t_s": t_s, "snapshot": snap}
            encoded = (json.dumps(record, ensure_ascii=False, sort_keys=True,
                                  allow_nan=False, separators=(",", ":")) + "\n"
                       ).encode("utf-8")
            with self.records_path.open("ab") as f:
                offset = f.tell()
                f.write(encoded)
                f.flush()
                os.fsync(f.fileno())
            self._offsets.append(offset)
            self._times.append(t_s)
            self._next_seq = seq + 1
            self._save_state_locked()
            return seq

    def commit_through(self, seq: int | None = None) -> int:
        """Atomically extend the visible prefix after a successful autosave."""
        with self._lock:
            target = self._next_seq - 1 if seq is None else int(seq)
            if target < self._committed_seq:
                return self._committed_seq
            if target >= self._next_seq:
                raise ValueError(f"cannot commit missing seq {target}")
            old = self._committed_seq
            self._committed_seq = target
            try:
                self._save_state_locked()
            except Exception:
                self._committed_seq = old
                raise
            return target

    def rollback(self) -> int:
        """Discard the complete uncommitted tail, retaining immutable seq 0..committed."""
        with self._lock:
            if self._next_seq == self._committed_seq + 1:
                return self._committed_seq
            end = self._offsets[self._committed_seq + 1]
            with self.records_path.open("r+b") as f:
                f.truncate(end)
                f.flush()
                os.fsync(f.fileno())
            del self._offsets[self._committed_seq + 1:]
            del self._times[self._committed_seq + 1:]
            self._next_seq = self._committed_seq + 1
            self._save_state_locked()
            return self._committed_seq

    def frame(self, seq: int) -> dict:
        """Read one committed ``{seq,t_s,snapshot}`` record; pending is inaccessible."""
        with self._lock:
            return self._read_frame_locked(int(seq))

    def _read_frame_locked(self, seq: int) -> dict:
        if seq < 0 or seq > self._committed_seq:
            raise InsufficientCommitted(f"snapshot seq {seq} is not committed")
        if seq >= self._next_seq:
            raise JournalError(f"snapshot seq {seq} is missing")
        with self.records_path.open("rb") as f:
            f.seek(self._offsets[seq])
            record = json.loads(f.readline())
        if int(record["seq"]) != seq:
            raise JournalError(f"journal offset for seq {seq} is corrupt")
        return record

    def committed_view(self) -> tuple[int, float]:
        with self._lock:
            return self._committed_seq, self._times[self._committed_seq]

    def time_at(self, seq: int) -> float:
        with self._lock:
            if seq < 0 or seq > self._committed_seq:
                raise InsufficientCommitted(f"snapshot seq {seq} is not committed")
            return self._times[seq]

    def interpolation_sources(self, t_s: float, *, through_seq: int | None = None
                              ) -> tuple[dict, dict]:
        """Return the two committed records bracketing ``t_s`` (or one twice).

        ``through_seq`` pins a worker segment to one committed view even if the
        evolution thread commits more snapshots while the segment is built.
        No extrapolation beyond that view is ever performed.
        """
        target = float(t_s)
        with self._lock:
            through = self._committed_seq if through_seq is None else int(through_seq)
            if through < 0 or through > self._committed_seq:
                raise InsufficientCommitted("invalid committed interpolation view")
            if target < self._times[0] and not _time_close(
                    target, self._times[0], self.dt_s):
                raise ValueError("cannot interpolate before journal anchor")
            if target > self._times[through] and not _time_close(
                    target, self._times[through], self.dt_s):
                raise InsufficientCommitted(
                    f"target {target} exceeds committed time {self._times[through]}")
            left = max(0, bisect.bisect_right(
                self._times, target, 0, through + 1) - 1)
            if _time_close(self._times[left], target, self.dt_s):
                right = left
            elif left >= through:
                raise InsufficientCommitted("interpolation needs a future endpoint")
            else:
                right = left + 1
            return self._read_frame_locked(left), self._read_frame_locked(right)


def _interpolate_snapshot(left: Mapping[str, Any], right: Mapping[str, Any],
                          t_s: float) -> dict:
    """Interpolate only quantities consumed by forcing, with continuous spin."""
    t0, t1 = _snapshot_time(left), _snapshot_time(right)
    if t1 < t0 or t_s < t0 - max(1e-6, abs(t1-t0)*1e-12) \
            or t_s > t1 + max(1e-6, abs(t1-t0)*1e-12):
        raise ValueError("invalid snapshot interpolation interval")
    w = 0.0 if t1 == t0 else min(1.0, max(0.0, (t_s - t0) / (t1 - t0)))
    out = copy.deepcopy(dict(left))
    out["t_days"] = float(t_s) / DAY
    if set(left["bodies"]) != set(right["bodies"]):
        raise ValueError("body set changed within the forcing journal")
    for name in left["bodies"]:
        a, b = left["bodies"][name], right["bodies"][name]
        dest = out["bodies"][name]
        for key in ("p", "v"):
            if key in a and key in b:
                va, vb = np.asarray(a[key], dtype=float), np.asarray(b[key], dtype=float)
                dest[key] = ((1.0-w)*va + w*vb).tolist()
        if "m" in a and "m" in b:
            dest["m"] = float((1.0-w)*float(a["m"]) + w*float(b["m"]))
    if set(left["spins"]) != set(right["spins"]):
        raise ValueError("spin set changed within the forcing journal")
    for name in left["spins"]:
        a, b = left["spins"][name], right["spins"][name]
        axis0 = np.asarray(a["axis"], dtype=float)
        axis1 = np.asarray(b["axis"], dtype=float)
        axis0 /= np.linalg.norm(axis0)
        axis1 /= np.linalg.norm(axis1)
        axis = (1.0-w)*axis0 + w*axis1
        norm = float(np.linalg.norm(axis))
        if norm <= 1e-15:
            raise ValueError(f"spin axis interpolation is singular for {name}")
        phases = np.unwrap([float(a.get("phase_rad", 0.0)),
                            float(b.get("phase_rad", 0.0))])
        dest = out["spins"][name]
        dest["axis"] = (axis / norm).tolist()
        dest["phase_rad"] = float((1.0-w)*phases[0] + w*phases[1])
        if "rate_rad_s" in a and "rate_rad_s" in b:
            dest["rate_rad_s"] = float(
                (1.0-w)*float(a["rate_rad_s"]) + w*float(b["rate_rad_s"]))
    left_stars = left.get("stars", {})
    right_stars = right.get("stars", {})
    if set(left_stars) != set(right_stars):
        raise ValueError("stellar set changed within the forcing journal")
    out.setdefault("stars", {})
    out["luminosity_w"] = {}
    for name in left_stars:
        a, b = left_stars[name], right_stars[name]
        dest = out["stars"][name]
        for key in ("luminosity_w", "teff_k", "radius_m"):
            if key in a and key in b:
                dest[key] = float((1.0-w)*float(a[key]) + w*float(b[key]))
        out["luminosity_w"][name] = float(dest["luminosity_w"])
    # Some light-weight Workspace stand-ins provide only the top-level map.
    if not left_stars and "luminosity_w" in left and "luminosity_w" in right:
        if set(left["luminosity_w"]) != set(right["luminosity_w"]):
            raise ValueError("stellar set changed within the forcing journal")
        out["luminosity_w"] = {
            name: float((1.0-w)*float(lum) + w*float(right["luminosity_w"][name]))
            for name, lum in left["luminosity_w"].items()
        }
    return out


def windows_to_wsl_path(path: str | Path) -> str:
    """Convert an absolute Windows path to /mnt/<drive>/... without a shell."""
    text = str(path)
    if text.startswith("/mnt/"):
        return text
    p = Path(path).absolute()
    if not p.drive or len(p.drive) < 2 or p.drive[1] != ":":
        raise ValueError(f"cannot convert non-drive Windows path to WSL: {path}")
    parts = [part.replace("\\", "/") for part in p.parts[1:]]
    return "/mnt/" + p.drive[0].lower() + "/" + "/".join(parts)


# The driver is deliberately data-only at the WSL boundary: every path and
# numerical setting arrives in segment JSON.  No workspace import is needed.
SEGMENT_DRIVER = r'''"""Generated by o2xygen server.climate_worker; do not edit a run copy."""
from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import uuid


def atomic_copy(source, destination):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp = destination.with_name("." + destination.name + ".tmp-" + uuid.uuid4().hex)
    try:
        with Path(source).open("rb") as src, tmp.open("wb") as dst:
            shutil.copyfileobj(src, dst)
            dst.flush()
            os.fsync(dst.fileno())
        os.replace(tmp, destination)
    finally:
        if tmp.exists():
            tmp.unlink()


def atomic_json(path, value):
    path = Path(path)
    tmp = path.with_name("." + path.name + ".tmp-" + uuid.uuid4().hex)
    try:
        with tmp.open("w", encoding="utf-8") as f:
            json.dump(value, f, ensure_ascii=False, sort_keys=True, allow_nan=False)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main():
    spec_path = Path(sys.argv[1])
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    if spec.get("protocol") != "o2xygen-climate-segment-v1":
        raise ValueError("unsupported climate segment protocol")
    radmod_path = (Path(spec["exoplasim_source"]) / "exoplasim" /
                   "plasim" / "src" / "radmod.f90")
    radmod_source = radmod_path.read_text(encoding="utf-8")
    required_patch_tokens = ("module forcingmod", "#O2XYGEN_FORCING_V1",
                             "forcing_native_start", "subroutine swr_multi",
                             "zdsalb", "eccf = 1.0")
    if any(token not in radmod_source for token in required_patch_tokens):
        raise RuntimeError(
            "ExoPlaSim lacks the O2xygen forcing/multi-star patch; "
            "apply patches/exoplasim-o2xygen.patch before running climate")
    sys.path.insert(0, spec["o2xygen_src"])
    sys.path.insert(0, spec["exoplasim_source"])
    import exoplasim as exo
    from o2xygen.climate import ClimateConfig, climate_grid, gas_constant, surface_gravity
    from o2xygen.climate_io import read_climate_npz, snapshot_summary
    from o2xygen.constants import DAY
    from o2xygen.world import load_world

    world = load_world(spec["world_path"])
    host = world.bodies[spec["body"]]
    config = ClimateConfig(**spec["config"])
    start = int(spec["start_step"])
    count = int(spec["count"])
    segment_dir = Path(spec["segment_dir"])
    workdir = Path(spec["workdir"])
    workdir.mkdir(parents=True, exist_ok=True)
    if os.name == "nt":
        project_root = Path(spec["o2xygen_src"]).parent
        msys2 = project_root.parent / "msys2"
        if not msys2.is_dir():
            raise RuntimeError(f"native Windows MSYS2 runtime not found: {msys2}")
        dll_directory = os.add_dll_directory(str(msys2 / "ucrt64" / "bin"))
        os.environ["PATH"] = (str(msys2 / "usr" / "bin") + ";" +
                              str(msys2 / "ucrt64" / "bin") + ";" +
                              os.environ.get("PATH", ""))
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OMPI_ALLOW_RUN_AS_ROOT"] = "1"
    os.environ["OMPI_ALLOW_RUN_AS_ROOT_CONFIRM"] = "1"
    forcing_file = Path(spec["forcing_path"])
    if sha256(forcing_file) != spec["forcing_sha256"]:
        raise RuntimeError("forcing segment hash mismatch before native run")
    rotationperiod = (host.rotation_period_s / DAY
                      if host.rotation_period_s and host.rotation_period_s > 0 else 1.0)
    # Native Windows Fortran is subject to MAX_PATH; use a short path relative
    # to the segment's native workdir instead of the long world/run path.
    forcing_namelist = "'" + os.path.relpath(forcing_file, workdir).replace("'", "''") + "'"
    gas_fields = {}
    for key, fraction in config.composition:
        if key in ("pN2", "pO2", "pCO2", "pAr", "pH2O", "pH2", "pHe",
                   "pNe", "pKr", "pCH4"):
            gas_fields[key] = float(fraction) * config.pressure_pa / 1.0e5
    model = exo.Model(workdir=str(workdir),
                      modelname=f"FORCING_{start:012d}",
                      resolution=config.resolution, layers=config.layers,
                      ncpus=int(spec.get("ncpus", 2)), outputtype=".npz")
    model.configure(
        aquaplanet=True, fixedorbit=True, eccentricity=0.0, obliquity=0.0,
        radius=host.radius_m / 6371220.0, gravity=surface_gravity(host),
        pressure=config.pressure_pa / 1.0e5, gascon=gas_constant(config),
        oceanalbedo=config.ocean_albedo, mldepth=config.mldepth_m,
        rotationperiod=rotationperiod, timestep=config.timestep_s / 60.0,
        runsteps=count, snapshots=count, writefrequency=1,
        highcadence={"toggle": 0, "start": 320, "end": 576, "interval": 4},
        restartfile=spec.get("restart_in"),
        otherargs={"NFORCING@radmod_namelist": "1",
                   "FORCING_FILE@radmod_namelist": forcing_namelist,
                   "N_RUN_YEARS@plasim_namelist": "0",
                   "N_RUN_MONTHS@plasim_namelist": "0",
                   "N_RUN_DAYS@plasim_namelist": "0"},
        **gas_fields)
    model.run(years=1, postprocess=False, crashifbroken=False)
    # Every segment has a private workdir and inityear=0.  The restart file
    # carries PlaSim's global nstep, so forcing start_step remains continuous.
    raw_snapshot = workdir / "MOST_SNAP.00000"
    raw_restart = workdir / "MOST_REST.00000"
    if not raw_snapshot.is_file():
        raise RuntimeError(f"native snapshot missing: {raw_snapshot}")
    if not raw_restart.is_file():
        raise RuntimeError(f"native restart missing: {raw_restart}")
    model.postprocess(str(raw_snapshot), None, ftype="snapshot",
                      log=str(segment_dir / "postprocess.log"),
                      crashifbroken=False)
    processed = Path(str(raw_snapshot) + ".npz")
    if not processed.is_file():
        raise RuntimeError(f"postprocessed snapshot missing: {processed}")
    latest_npz = Path(spec["latest_npz"])
    restart_out = Path(spec["restart_out"])
    atomic_copy(processed, latest_npz)
    atomic_copy(raw_restart, restart_out)
    data = read_climate_npz(latest_npz)
    stats = snapshot_summary(data, climate_grid(config.resolution))
    result = {"protocol": "o2xygen-climate-result-v1",
              "start_step": start, "count": count,
              "native_step": start + count,
              "forcing_sha256": sha256(forcing_file),
              "latest_npz_sha256": sha256(latest_npz),
              "restart_sha256": sha256(restart_out), "stats": stats}
    atomic_json(spec["result_path"], result)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
'''


class WSLRunner:
    """Execute one segment through ``wsl -d Ubuntu -- ... segment_driver.py``.

    ``executor`` is an optional test/seam callable ``(command, log_path) ->
    returncode``.  The default uses ``subprocess.run`` with stdout/stderr
    redirected to the segment log.  A fake executor can therefore exercise the
    complete command/spec/result protocol without invoking WSL.
    """

    def __init__(self, *, distro: str = "Ubuntu",
                 python_path: str | Path | None = None,
                 exoplasim_source: str | Path | None = None,
                 executor: Callable[[list[str], Path], int | None] | None = None):
        project_root = Path(__file__).resolve().parents[1]
        self.distro = distro
        self.python_path = Path(python_path) if python_path is not None else \
            project_root / ".climate-venv" / "bin" / "python"
        self.exoplasim_source = Path(exoplasim_source) if exoplasim_source is not None \
            else project_root.parent / "ExoPlaSim-master"
        self._executor = executor

    @staticmethod
    def _execute(command: list[str], log_path: Path) -> int:
        with log_path.open("a", encoding="utf-8") as log:
            completed = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT,
                                       text=True, check=False)
        return int(completed.returncode)

    def run(self, spec_path: str | Path, log_path: str | Path) -> dict:
        spec_path, log_path = Path(spec_path), Path(log_path)
        spec = json.loads(spec_path.read_text(encoding="utf-8"))
        driver_spec = dict(spec)
        driver_spec["exoplasim_source"] = str(self.exoplasim_source.absolute())
        for key in ("run_dir", "segment_dir", "world_path", "workdir",
                    "forcing_path", "restart_out", "latest_npz", "result_path",
                    "o2xygen_src", "exoplasim_source"):
            driver_spec[key] = windows_to_wsl_path(driver_spec[key])
        if driver_spec.get("restart_in"):
            driver_spec["restart_in"] = windows_to_wsl_path(driver_spec["restart_in"])
        driver_spec_path = spec_path.with_name("driver_spec.json")
        _atomic_write_json(driver_spec_path, driver_spec)
        driver_path = spec_path.with_name("segment_driver.py")
        _atomic_write_bytes(driver_path, SEGMENT_DRIVER.encode("utf-8"))
        command = ["wsl", "-d", self.distro, "--",
                   windows_to_wsl_path(self.python_path),
                   windows_to_wsl_path(driver_path),
                   windows_to_wsl_path(driver_spec_path)]
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf-8") as log:
            log.write("command: " + json.dumps(command, ensure_ascii=False) + "\n")
            log.flush()
        try:
            code = (self._executor or self._execute)(command, log_path)
            code = 0 if code is None else int(code)
        except Exception as exc:
            with log_path.open("a", encoding="utf-8") as log:
                log.write("executor error: " + traceback.format_exc() + "\n")
            raise RuntimeError(f"WSL climate execution failed: {exc}") from exc
        if code != 0 and "E_ACCESSDENIED" in log_path.read_text(encoding="utf-8", errors="replace"):
            # WSL can report E_ACCESSDENIED once while its distro is starting.
            # Retry only this explicitly identified transient condition once;
            # every persistent permission/protocol error remains fatal.
            time.sleep(0.5)
            code = (self._executor or self._execute)(command, log_path)
        if code != 0:
            raise RuntimeError(
                f"WSL climate driver exited {code}; see {log_path}")
        result_path = Path(spec["result_path"])
        try:
            result = json.loads(result_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise RuntimeError(
                f"WSL driver returned no valid result JSON: {result_path}") from exc
        return result


class NativeRunner(WSLRunner):
    """Run the same native GCM on Windows without a Python->WSL boundary."""

    def __init__(self, *, python_path: str | Path | None = None,
                 exoplasim_source: str | Path | None = None,
                 executor: Callable[[list[str], Path], int | None] | None = None):
        super().__init__(exoplasim_source=exoplasim_source, executor=executor)
        project_root = Path(__file__).resolve().parents[1]
        self.python_path = Path(python_path) if python_path is not None else \
            project_root / ".climate-venv-win" / "Scripts" / "python.exe"

    def run(self, spec_path: str | Path, log_path: str | Path) -> dict:
        spec_path, log_path = Path(spec_path), Path(log_path)
        spec = json.loads(spec_path.read_text(encoding="utf-8"))
        driver_spec = dict(spec)
        driver_spec["exoplasim_source"] = str(self.exoplasim_source.absolute())
        driver_spec["ncpus"] = 1  # native Windows uses mpimod_stub
        driver_spec_path = spec_path.with_name("driver_spec.json")
        _atomic_write_json(driver_spec_path, driver_spec)
        driver_path = spec_path.with_name("segment_driver.py")
        _atomic_write_bytes(driver_path, SEGMENT_DRIVER.encode("utf-8"))
        command = [str(self.python_path), str(driver_path), str(driver_spec_path)]
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf-8") as log:
            log.write("native command: " + json.dumps(command, ensure_ascii=False) + "\n")
            log.flush()
        try:
            code = (self._executor or self._execute)(command, log_path)
            code = 0 if code is None else int(code)
        except Exception as exc:
            with log_path.open("a", encoding="utf-8") as log:
                log.write("executor error: " + traceback.format_exc() + "\n")
            raise RuntimeError(f"native climate execution failed: {exc}") from exc
        if code != 0:
            raise RuntimeError(f"native climate driver exited {code}; see {log_path}")
        return json.loads(Path(spec["result_path"]).read_text(encoding="utf-8"))


def _path_component(name: str) -> str:
    # Preserve Unicode body names while preventing path traversal/reserved
    # separators.  The manifest always retains the original authoritative name.
    cleaned = "".join("_" if c in '<>:"/\\|?*' or ord(c) < 32 else c
                      for c in name).rstrip(" .")
    return cleaned if cleaned and cleaned not in (".", "..") else "_"


def _relative(run_dir: Path, path: Path) -> str:
    return path.resolve().relative_to(run_dir.resolve()).as_posix()


def _resolve_artifact(run_dir: Path, value: str | None) -> Path | None:
    if not value:
        return None
    candidate = (run_dir / value).resolve()
    try:
        candidate.relative_to(run_dir.resolve())
    except ValueError as exc:
        raise JournalError("manifest artifact escapes the climate run directory") from exc
    return candidate


class ClimateJob:
    """Real-time asynchronous climate worker tied to one EvolutionJob epoch.

    ``body`` is normally the authoritative body name; a Body instance is also
    accepted.  ``config`` may be a ClimateConfig, its dict form, or None to use
    ``default_climate``.  ``snapshot0``/``anchor_s`` are optional integration
    seams; normally they are obtained from ``ws.state_at(None)``/``ws.sim.t_s``
    exactly once for a new run.

    ``native_step`` is the NEXT unexecuted native step.  It advances only after
    the runner's NPZ, restart, result metadata, and manifest have all succeeded.
    """

    def __init__(self, ws, world_path: str | Path, body, config,
                 *, runner=None, segment_steps: int | None = None,
                 snapshot0: Mapping[str, Any] | None = None,
                 anchor_s: float | None = None,
                 poll_interval_s: float = 0.25):
        self.ws = ws
        self.world_path = Path(world_path)
        if self.world_path.suffix != ".oxygen":
            self.world_path = self.world_path.with_suffix(".oxygen")
        self.body = str(getattr(body, "name", body))
        host = body if hasattr(body, "mass_kg") else ws.system.bodies[self.body]
        if config is None:
            config = default_climate(host)
            if config is None:
                raise ValueError(f"climate is not enabled for {self.body!r}")
        if isinstance(config, Mapping):
            config = ClimateConfig(**dict(config))
        if not isinstance(config, ClimateConfig):
            raise TypeError("config must be ClimateConfig, a mapping, or None")
        self.config: ClimateConfig = config
        self.dt_s = float(config.timestep_s)
        self.config_hash = climate_fingerprint(host, config)
        self.anchor_s = float(ws.sim.t_s if anchor_s is None else anchor_s)
        astro = getattr(ws.system, "astro_frame", {}) or {}
        epoch0 = float(astro.get("epoch_jd_tt", 2451545.0)) \
            if isinstance(astro, Mapping) else 2451545.0
        self.epoch_jd_tt = epoch0 + self.anchor_s / DAY
        # Autosave rebases local sim time to zero.  Only the absolute epoch can
        # distinguish independent runs across those saves; same-epoch resume
        # still maps to exactly the same directory.
        epoch_key = f"{round(self.epoch_jd_tt * DAY * 1000):020d}"
        self.run_dir = (self.world_path.parent / "climate" /
                        _path_component(self.body) / self.config_hash / epoch_key)
        self.manifest_path = self.run_dir / "manifest.json"
        legacy_dir = self.world_path.parent / "climate" / _path_component(self.body) / self.config_hash
        legacy_manifest = legacy_dir / "manifest.json"
        if not self.manifest_path.exists() and legacy_manifest.exists():
            try:
                legacy = json.loads(legacy_manifest.read_text(encoding="utf-8"))
                if (_time_close(float(legacy.get("anchor_s", math.nan)),
                                self.anchor_s, self.dt_s)
                        and abs(float(legacy.get("epoch_jd_tt", math.nan))
                                - self.epoch_jd_tt) <= self.dt_s / DAY):
                    self.run_dir = legacy_dir
                    self.manifest_path = legacy_manifest
            except (OSError, ValueError, TypeError, json.JSONDecodeError):
                pass
        if not math.isfinite(self.anchor_s):
            raise ValueError("climate anchor must be finite")
        self.system = ws.system
        self.poll_interval_s = float(poll_interval_s)
        if self.poll_interval_s <= 0:
            raise ValueError("poll_interval_s must be positive")
        if runner is None:
            native_python = Path(__file__).resolve().parents[1] / ".climate-venv-win" / "Scripts" / "python.exe"
            runner = NativeRunner() if os.name == "nt" and native_python.exists() else WSLRunner()
        self.runner = runner
        self._state_lock = threading.RLock()
        self._run_lock = threading.Lock()
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._finish = False
        self._thread: threading.Thread | None = None
        self.journal: ForcingJournal | None = None
        self.native_step = 0
        self.consumed_seq = -1
        self.published_t_s: float | None = None
        self.error: str | None = None
        self.state = "waiting"
        self._restart_path: Path | None = None
        self._segments: list[dict] = []
        self._stats: dict = {}
        existing: dict | None = None
        if self.manifest_path.exists():
            try:
                existing = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            except Exception as exc:
                self._manifest = {}
                self._recovery(f"cannot read climate manifest: {exc}")
                return
        if existing is not None:
            mismatch = self._manifest_epoch_mismatch(existing, segment_steps)
            self._manifest = existing
            self.native_step = int(existing.get("native_step", 0))
            self.consumed_seq = int(existing.get("consumed_seq", -1))
            published = existing.get("published_t_s")
            self.published_t_s = None if published is None else float(published)
            self._segments = list(existing.get("segments", []))
            self._stats = dict(existing.get("stats", {}))
            self.segment_steps = int(existing.get("segment_steps",
                                                  segment_steps or DEFAULT_SEGMENT_STEPS))
            if mismatch:
                self._recovery(mismatch)
                return
        else:
            self.segment_steps = DEFAULT_SEGMENT_STEPS if segment_steps is None \
                else int(segment_steps)
            self._manifest = {}
        if self.segment_steps < 1:
            raise ValueError("segment_steps must be positive")
        try:
            need_initial = not (self.run_dir / "journal" / "state.json").exists()
            if snapshot0 is None and need_initial:
                # This is the only live-workspace read.  It is never repeated by
                # the worker and no lock is held during interpolation/WSL.
                snapshot0 = ws.state_at(None)
                for star in self.system.stars():
                    lum = float(snapshot0.get("luminosity_w", {}).get(star.name, 0.0))
                    teff = float(snapshot0.get("stars", {}).get(star.name, {}).get("teff_k", 0.0))
                    if not math.isfinite(lum) or lum <= 0.0 or not math.isfinite(teff) or teff <= 0.0:
                        raise RuntimeError(f"stellar climate input is not ready for {star.name}")
            self.journal = ForcingJournal(
                self.run_dir, anchor_s=self.anchor_s, dt_s=self.dt_s,
                snapshot0=snapshot0)
            if existing is not None:
                self._restore_cursor(existing)
                if self.state == "recovery_required":
                    return
            else:
                self._restart_path = None
                self._manifest = self._base_manifest()
                self._write_manifest()
        except JournalError as exc:
            self._recovery(str(exc))
            return
        except Exception:
            # Invalid initial input should remain a loud constructor error;
            # only an existing incompatible/corrupt run becomes recoverable.
            if existing is None:
                raise
            self._recovery(traceback.format_exc(limit=3))

    def _base_manifest(self) -> dict:
        committed, committed_t = self.journal.committed_view()
        return {
            "format": RUN_FORMAT, "version": 1,
            "body": self.body, "config_hash": self.config_hash,
            "config": asdict(self.config),
            "anchor_s": self.anchor_s, "epoch_jd_tt": self.epoch_jd_tt,
            "dt_s": self.dt_s, "segment_steps": self.segment_steps,
            "committed_seq": committed, "native_step": self.native_step,
            "consumed_seq": self.consumed_seq,
            "committed_t_s": committed_t,
            "published_t_s": self.published_t_s,
            "status": self.state, "error": self.error,
            "restart": None, "latest_npz": None, "segment_sha256": None,
            "segments": self._segments, "stats": self._stats,
            "needed_t_s": None, "updated_at_s": time.time(),
        }

    def _manifest_epoch_mismatch(self, manifest: Mapping[str, Any],
                                 requested_steps: int | None) -> str | None:
        if manifest.get("format") != RUN_FORMAT or manifest.get("version") != 1:
            return "unsupported climate manifest format"
        if manifest.get("config_hash") != self.config_hash:
            return "climate config hash mismatch; recovery_required"
        if manifest.get("body") != self.body:
            return "climate body mismatch; recovery_required"
        try:
            if not _time_close(float(manifest["anchor_s"]), self.anchor_s, self.dt_s):
                return (f"climate epoch anchor mismatch: stored {manifest['anchor_s']}, "
                        f"requested {self.anchor_s}; recovery_required")
            if not math.isclose(float(manifest["epoch_jd_tt"]), self.epoch_jd_tt,
                                rel_tol=0.0, abs_tol=1e-9):
                return "absolute astronomical epoch mismatch; recovery_required"
            if not _time_close(float(manifest["dt_s"]), self.dt_s, self.dt_s):
                return "climate timestep mismatch; recovery_required"
            if requested_steps is not None and int(manifest["segment_steps"]) \
                    != int(requested_steps):
                return "climate segment size mismatch; recovery_required"
        except Exception as exc:
            return f"invalid climate manifest epoch: {exc}"
        return None

    def _restore_cursor(self, manifest: Mapping[str, Any]) -> None:
        if self.native_step < 0 or self.consumed_seq >= self.journal.next_seq:
            raise JournalError("invalid native/journal resume cursor")
        if self.consumed_seq > self.journal.committed_seq:
            raise JournalError("resume cursor references an uncommitted snapshot")
        if self.native_step == 0:
            if self._segments:
                raise JournalError("segment history exists at native_step 0")
            self._restart_path = None
        else:
            if not self._segments:
                raise JournalError("native cursor has no segment/restart history")
            last = self._segments[-1]
            if int(last["start_step"]) + int(last["count"]) != self.native_step:
                raise JournalError("last segment does not meet native_step")
            forcing = _resolve_artifact(self.run_dir, last.get("forcing"))
            restart = _resolve_artifact(self.run_dir, last.get("restart"))
            latest = _resolve_artifact(self.run_dir, last.get("latest_npz"))
            if forcing is None or restart is None or latest is None:
                raise JournalError("segment metadata lacks forcing/restart/NPZ paths")
            for path in (forcing, restart, latest):
                if not path.is_file() or path.stat().st_size == 0:
                    raise JournalError(f"resume artifact is missing/empty: {path}")
            if _sha256(forcing) != last.get("forcing_sha256"):
                raise JournalError("committed forcing segment hash changed")
            if last.get("restart_sha256") and _sha256(restart) != last["restart_sha256"]:
                raise JournalError("segment restart hash changed")
            self._restart_path = restart
        status = manifest.get("status", "waiting")
        self.error = manifest.get("error")
        if status == "error" and self.error:
            self.state = "error"
        else:
            self.state = "waiting"
            self.error = None

    def _recovery(self, message: str) -> None:
        self.state = "recovery_required"
        self.error = str(message)
        # Deliberately do not write the manifest: a new epoch must never reset
        # native_step or replace the previous run's restart cursor.

    @property
    def committed_seq(self) -> int:
        return -1 if self.journal is None else self.journal.committed_seq

    @property
    def next_seq(self) -> int:
        return 0 if self.journal is None else self.journal.next_seq

    @property
    def latest_npz_path(self) -> Path:
        return self.run_dir / "latest.npz"

    def after_chunk(self, snapshot: Mapping[str, Any]) -> int:
        if self.journal is None or self.state == "recovery_required":
            raise RuntimeError("climate recovery is required; snapshot was not journaled")
        return self.journal.after_chunk(snapshot)

    def commit_through(self, seq: int | None = None) -> int:
        if self.journal is None or self.state == "recovery_required":
            raise RuntimeError("climate recovery is required; cannot commit")
        committed = self.journal.commit_through(seq)
        self._write_manifest()
        self._wake.set()
        return committed

    def rollback(self) -> int:
        if self.journal is None:
            return -1
        committed = self.journal.rollback()
        self._write_manifest()
        self._wake.set()
        return committed

    def _write_manifest(self, **updates) -> None:
        if self.journal is None or self.state == "recovery_required":
            return
        with self._state_lock:
            if not self._manifest:
                self._manifest = self._base_manifest()
            self._manifest.update(updates)
            committed, committed_t = self.journal.committed_view()
            self._manifest.update({
                "committed_seq": committed, "committed_t_s": committed_t,
                "native_step": self.native_step, "consumed_seq": self.consumed_seq,
                "published_t_s": self.published_t_s,
                "restart": (_relative(self.run_dir, self._restart_path)
                            if self._restart_path else None),
                "latest_npz": (_relative(self.run_dir, self.latest_npz_path)
                               if self.latest_npz_path.exists() else None),
                "segment_sha256": (self._segments[-1]["forcing_sha256"]
                                   if self._segments else None),
                "segments": self._segments, "stats": self._stats,
                "status": self.state, "error": self.error,
                "updated_at_s": time.time(),
            })
            _atomic_write_json(self.manifest_path, self._manifest)

    def status(self) -> dict:
        with self._state_lock:
            out = copy.deepcopy(self._manifest)
        out.update({
            "body": self.body, "config_hash": self.config_hash,
            "run_dir": str(self.run_dir), "anchor_s": self.anchor_s,
            "dt_s": self.dt_s, "native_step": self.native_step,
            "consumed_seq": self.consumed_seq,
            "published_t_s": self.published_t_s,
            "status": self.state, "state": self.state, "error": self.error,
            "committed_seq": self.committed_seq, "next_seq": self.next_seq,
            "pending_seq": (self.journal.pending_seq if self.journal else None),
            "latest_npz": str(self.latest_npz_path),
        })
        if self.journal is not None:
            out["committed_t_s"] = self.journal.committed_t_s
        return out

    def _call_runner(self, spec_path: Path, log_path: Path):
        with log_path.open("a", encoding="utf-8") as log:
            log.write(f"segment preparation complete at {time.time():.6f}\n")
        if hasattr(self.runner, "run"):
            return self.runner.run(spec_path, log_path)
        return self.runner(spec_path, log_path)

    def _prepare_segment(self, start: int, view_seq: int,
                         count: int | None = None) -> tuple[dict, int]:
        segment_dir = self.run_dir / "segments" / f"segment-{start:012d}"
        segment_dir.mkdir(parents=True, exist_ok=True)
        count = self.segment_steps if count is None else int(count)
        if count < 1:
            raise ValueError("native segment must contain at least one step")
        frames = []
        consumed_seq = 0
        for native_step in range(start, start + count):
            target = self.anchor_s + native_step * self.dt_s
            left, right = self.journal.interpolation_sources(
                target, through_seq=view_seq)
            consumed_seq = max(consumed_seq, int(left["seq"]), int(right["seq"]))
            snapshot = _interpolate_snapshot(
                left["snapshot"], right["snapshot"], target)
            frame = forcing_at(self.system, snapshot, self.body,
                               self.config.resolution)
            # Avoid a t_days round-trip changing the exact native protocol time.
            frame["t_s"] = target
            frames.append(frame)
        forcing_path = segment_dir / "forcing.txt"
        if forcing_path.exists():
            # Never replace an immutable segment.  Regenerate a candidate and
            # compare hashes so an interrupted retry can safely reuse it.
            candidate = segment_dir / f".forcing-check-{uuid.uuid4().hex}.txt"
            try:
                candidate_info = write_forcing_segment(
                    candidate, start, self.dt_s, frames)
                if _sha256(forcing_path) != candidate_info["sha256"]:
                    raise RuntimeError(
                        f"immutable forcing segment differs at {forcing_path}")
                forcing_info = dict(candidate_info)
                forcing_info["path"] = str(forcing_path)
            finally:
                if candidate.exists():
                    candidate.unlink()
        else:
            forcing_info = write_forcing_segment(
                forcing_path, start, self.dt_s, frames)
        restart_out = segment_dir / "segment.restart"
        latest_npz = segment_dir / "latest.npz"
        result_path = segment_dir / "result.json"
        spec = {
            "protocol": SEGMENT_PROTOCOL,
            "run_dir": str(self.run_dir.absolute()),
            "segment_dir": str(segment_dir.absolute()),
            "world_path": str(self.world_path.absolute()),
            "o2xygen_src": str((Path(__file__).resolve().parents[1] / "src").absolute()),
            "exoplasim_source": str((Path(__file__).resolve().parents[2] /
                                     "ExoPlaSim-master").absolute()),
            "body": self.body, "config_hash": self.config_hash,
            "config": asdict(self.config),
            "anchor_s": self.anchor_s, "dt_s": self.dt_s,
            "start_step": start, "count": count,
            "workdir": str((segment_dir / "native").absolute()),
            "forcing_path": str(forcing_path.absolute()),
            "forcing_sha256": forcing_info["sha256"],
            "restart_in": (str(self._restart_path.absolute())
                           if self._restart_path else None),
            "restart_out": str(restart_out.absolute()),
            "latest_npz": str(latest_npz.absolute()),
            "result_path": str(result_path.absolute()),
            "journal_view_seq": view_seq, "consumed_seq": consumed_seq,
        }
        spec_path = segment_dir / "segment.json"
        if spec_path.exists():
            previous = json.loads(spec_path.read_text(encoding="utf-8"))
            if previous != json.loads(_json_bytes(spec)):
                raise RuntimeError(f"immutable segment spec changed: {spec_path}")
        else:
            _atomic_write_json(spec_path, spec)
        return spec, consumed_seq

    @staticmethod
    def _validate_result(result: Mapping[str, Any], spec: Mapping[str, Any]) -> None:
        if not isinstance(result, Mapping):
            raise RuntimeError("native runner did not return a result mapping")
        if result.get("protocol") != RESULT_PROTOCOL:
            raise RuntimeError("native runner returned an unsupported result protocol")
        expected_end = int(spec["start_step"]) + int(spec["count"])
        if int(result.get("start_step", -1)) != int(spec["start_step"]) \
                or int(result.get("count", -1)) != int(spec["count"]) \
                or int(result.get("native_step", -1)) != expected_end:
            raise RuntimeError("native runner result has the wrong step range")
        if result.get("forcing_sha256") != spec["forcing_sha256"]:
            raise RuntimeError("native runner result has the wrong forcing hash")
        for key in ("restart_out", "latest_npz"):
            path = Path(spec[key])
            if not path.is_file() or path.stat().st_size == 0:
                raise RuntimeError(f"native runner output is missing/empty: {path}")
        if result.get("latest_npz_sha256") and \
                result["latest_npz_sha256"] != _sha256(spec["latest_npz"]):
            raise RuntimeError("native latest.npz hash does not match result")
        if result.get("restart_sha256") and \
                result["restart_sha256"] != _sha256(spec["restart_out"]):
            raise RuntimeError("native restart hash does not match result")
        if not isinstance(result.get("stats", {}), Mapping):
            raise RuntimeError("native result stats must be an object")

    def _publish(self, spec: dict, result: Mapping[str, Any],
                 consumed_seq: int) -> None:
        start = int(spec["start_step"])
        count = int(spec["count"])
        end = start + count - 1
        restart = Path(spec["restart_out"])
        latest = Path(spec["latest_npz"])
        forcing = Path(spec["forcing_path"])
        result_path = Path(spec["result_path"])
        _atomic_write_json(result_path, result)
        stats = dict(result.get("stats", {}))
        entry = {
            "start_step": start, "end_step": end, "count": count,
            "dt_s": self.dt_s,
            "forcing": _relative(self.run_dir, forcing),
            "forcing_sha256": _sha256(forcing),
            "restart": _relative(self.run_dir, restart),
            "restart_sha256": _sha256(restart),
            "latest_npz": _relative(self.run_dir, latest),
            "latest_npz_sha256": _sha256(latest),
            "result": _relative(self.run_dir, result_path),
            "consumed_seq": consumed_seq,
            "published_t_s": self.anchor_s + (end + 1) * self.dt_s,
            "stats": stats,
        }
        # Publish the convenient consumer alias before advancing the durable
        # cursor.  A crash can repeat this copy, but can never skip a native step.
        _atomic_copy(latest, self.latest_npz_path)
        with self._state_lock:
            new_segments = copy.deepcopy(self._segments)
            new_segments.append(entry)
            new_stats = {"completed_segments": len(new_segments),
                         "last_segment": stats}
            committed, committed_t = self.journal.committed_view()
            new_manifest = copy.deepcopy(self._manifest)
            new_manifest.update({
                "native_step": end + 1, "consumed_seq": consumed_seq,
                "committed_seq": committed, "committed_t_s": committed_t,
                "published_t_s": self.anchor_s + (end + 1) * self.dt_s,
                "restart": _relative(self.run_dir, restart),
                "latest_npz": _relative(self.run_dir, self.latest_npz_path),
                "segment_sha256": entry["forcing_sha256"],
                "segments": new_segments, "stats": new_stats,
                "status": "ready", "error": None, "needed_t_s": None,
                "updated_at_s": time.time(),
            })
            _atomic_write_json(self.manifest_path, new_manifest)
            self._manifest = new_manifest
            self._segments = new_segments
            self._stats = new_stats
            self._restart_path = restart
            self.native_step = end + 1
            self.consumed_seq = consumed_seq
            self.published_t_s = self.anchor_s + (end + 1) * self.dt_s
            self.state = "ready"
            self.error = None

    def run_once(self) -> bool:
        """Build/run at most one complete segment; return True iff committed.

        Missing committed frames are normal backpressure (status=waiting).
        Runner and output failures set status=error and leave native_step fixed.
        Use ``retry()`` after repairing a native failure.
        """
        if self.journal is None or self.state in (
                "error", "recovery_required", "stopped"):
            return False
        if not self._run_lock.acquire(blocking=False):
            return False
        try:
            if self._stop.is_set():
                return False
            start = self.native_step
            view_seq, committed_t = self.journal.committed_view()
            count = self.segment_steps
            if self._finish:
                tolerance = max(1e-6, self.dt_s * 1e-9)
                available_steps = max(0, int(math.floor(
                    (committed_t - self.anchor_s + tolerance) / self.dt_s)))
                count = min(count, max(0, available_steps - start))
                if count == 0:
                    self.state, self.error = "done", None
                    self._write_manifest(needed_t_s=None)
                    return False
            end_t = self.anchor_s + (start + count - 1) * self.dt_s
            if end_t > committed_t and not _time_close(end_t, committed_t, self.dt_s):
                self.state, self.error = "waiting", None
                self._write_manifest(needed_t_s=end_t)
                return False
            self.state, self.error = "running", None
            self._write_manifest(needed_t_s=None)
            spec, consumed = self._prepare_segment(start, view_seq, count)
            spec_path = Path(spec["segment_dir"]) / "segment.json"
            log_path = Path(spec["segment_dir"]) / "runner.log"
            if self._stop.is_set():
                self.state = "stopped"
                self._write_manifest()
                return False
            result = self._call_runner(spec_path, log_path)
            if result is None:
                result = json.loads(Path(spec["result_path"]).read_text(encoding="utf-8"))
            self._validate_result(result, spec)
            self._publish(spec, result, consumed)
            return True
        except InsufficientCommitted:
            self.state, self.error = "waiting", None
            self._write_manifest(needed_t_s=end_t)
            return False
        except Exception as exc:
            self.state = "error"
            self.error = f"{type(exc).__name__}: {exc}"
            try:
                if 'log_path' in locals():
                    with log_path.open("a", encoding="utf-8") as log:
                        log.write(traceback.format_exc() + "\n")
            finally:
                try:
                    self._write_manifest()
                except Exception:
                    # The in-memory error remains visible even if the disk is
                    # also broken; never turn this into a false native advance.
                    pass
            return False
        finally:
            self._run_lock.release()

    def retry(self) -> None:
        """Clear a native error without changing any cursor; then allow retry."""
        with self._state_lock:
            if self.state == "error":
                self.state, self.error = "waiting", None
                self._write_manifest()
                self._wake.set()

    def _run(self) -> None:
        while not self._stop.is_set():
            if self._finish:
                committed_t = self.journal.committed_t_s
                tolerance = max(1e-6, self.dt_s * 1e-9)
                available_steps = max(0, int(math.floor(
                    (committed_t - self.anchor_s + tolerance) / self.dt_s)))
                if self.native_step >= available_steps:
                    self.state = "done"
                    self._write_manifest()
                    break
            if self.state in ("error", "recovery_required", "stopped"):
                break
            self._wake.clear()
            progressed = self.run_once()
            if not progressed:
                self._wake.wait(self.poll_interval_s)

    def start(self) -> threading.Thread:
        with self._state_lock:
            if self._thread and self._thread.is_alive():
                return self._thread
            self._stop.clear()
            if self.state == "stopped":
                self.state = "waiting"
            self._thread = threading.Thread(target=self._run, daemon=True,
                                            name=f"o2xygen-climate-{self.body}")
            self._thread.start()
            return self._thread

    def finish(self) -> None:
        """Stop only after the complete committed prefix has been consumed."""
        self._finish = True
        self._wake.set()

    def stop(self) -> None:
        self._stop.set()
        self._wake.set()
        with self._state_lock:
            if self.state not in ("error", "recovery_required"):
                self.state = "stopped"
                self._write_manifest()

    def wait(self, timeout: float | None = None) -> bool:
        thread = self._thread
        if thread is None:
            return True
        thread.join(timeout)
        return not thread.is_alive()


__all__ = [
    "ClimateJob", "ForcingJournal", "WSLRunner", "NativeRunner", "JournalError",
    "InsufficientCommitted", "SEGMENT_DRIVER", "SEGMENT_PROTOCOL",
    "RESULT_PROTOCOL", "DEFAULT_SEGMENT_STEPS", "windows_to_wsl_path",
]
