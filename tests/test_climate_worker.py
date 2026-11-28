"""Committed-prefix climate worker tests; no test invokes WSL or ExoPlaSim."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "server"))

from o2xygen.climate import default_climate
from o2xygen.constants import DAY
from o2xygen.system import Body, System
from climate_worker import (
    ClimateJob,
    ForcingJournal,
    InsufficientCommitted,
    WSLRunner,
    _interpolate_snapshot,
    windows_to_wsl_path,
)


def _sha256(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _system() -> System:
    system = System("climate-test")
    system.add(Body(
        "Sun", "star", mass_kg=1.98847e30, radius_m=6.957e8,
        luminosity_w=3.828e26,
        extra={"mini_msun": 1.0, "feh": 0.0, "age0_gyr": 4.6,
               "teff_k": 5772.0},
    ))
    system.add(Body(
        "Earth", "body", mass_kg=5.97237e24, radius_m=6.371e6,
        albedo=0.3, spin_axis=np.array([0.0, 0.0, 1.0]),
        spin_rate_rad_s=2.0 * np.pi / DAY,
        extra={
            "climate": {"enabled": True, "resolution": "T21",
                        "layers": 10, "timestep_s": 60.0},
            "atmosphere": {
                "surface_model": "solid", "surface_pressure_pa": 101325.0,
                "mean_molecular_weight": 28.97,
                "composition": {"N2": 0.78, "O2": 0.22},
            },
        },
    ))
    return system


def _snapshot(ws, t_s: float, *, phase=None, luminosity=None, teff=None,
              x_offset=0.0) -> dict:
    seq = float(t_s / ws.config.timestep_s)
    if phase is None:
        phase = (0.25 * seq) % (2.0 * np.pi)
    if luminosity is None:
        luminosity = 3.828e26 * (1.0 + 1e-8 * seq)
    if teff is None:
        teff = 5772.0 + seq
    return {
        "t_days": float(t_s) / DAY,
        "dt_s": 1.0,
        "bodies": {
            "Sun": {"p": [0.0, 0.0, 0.0], "v": [0.0, 0.0, 0.0],
                    "m": 1.98847e30},
            "Earth": {"p": [1.495978707e11 + x_offset + seq * 10.0,
                              seq * 20.0, 0.0],
                      "v": [0.0, 29780.0, 0.0], "m": 5.97237e24},
        },
        "spins": {
            "Sun": {"axis": [0.0, 0.0, 1.0], "rate_rad_s": 1e-6,
                    "phase_rad": 0.0},
            "Earth": {"axis": [0.0, 0.0, 2.0 + seq],
                      "rate_rad_s": 2.0 * np.pi / DAY,
                      "phase_rad": float(phase)},
        },
        "stars": {"Sun": {"luminosity_w": float(luminosity),
                           "teff_k": float(teff), "radius_m": 6.957e8}},
        "luminosity_w": {"Sun": float(luminosity)},
    }


class _TrackedLock:
    def __init__(self):
        self.lock = threading.Lock()
        self.depth = 0

    def __enter__(self):
        self.lock.acquire()
        self.depth += 1

    def __exit__(self, *args):
        self.depth -= 1
        self.lock.release()


class _Workspace:
    """Minimal real-System workspace; state_at uses its tracked live lock."""
    def __init__(self):
        self.system = _system()
        self.config = default_climate(self.system.bodies["Earth"])
        self.sim = SimpleNamespace(t_s=0.0, dt_s=1.0)
        self.lock = _TrackedLock()
        self.speed = 1.0
        self.state_calls = 0

    def state_at(self, t_days):
        assert t_days is None
        with self.lock:
            self.state_calls += 1
            return _snapshot(self, self.sim.t_s)


class FakeRunner:
    """Implement the runner protocol and create deterministic fake artifacts."""
    def __init__(self, ws, *, fail=False):
        self.ws = ws
        self.fail = fail
        self.calls = []
        self.forcing_records = []
        self.live_t_s = ws.sim.t_s

    def run(self, spec_path, log_path):
        spec_path, log_path = Path(spec_path), Path(log_path)
        spec = json.loads(spec_path.read_text(encoding="utf-8"))
        self.calls.append(spec)
        # The native call must be decoupled from both the WS lock and live clock.
        assert self.ws.lock.depth == 0
        assert self.ws.sim.t_s == self.live_t_s
        with log_path.open("a", encoding="utf-8") as log:
            log.write(f"fake native start {spec['start_step']}\n")
        if self.fail:
            raise RuntimeError("injected native failure")
        lines = Path(spec["forcing_path"]).read_text(encoding="ascii").splitlines()
        records = [[float(x) for x in line.split()] for line in lines[1:]]
        self.forcing_records.append({"header": lines[0], "records": records})
        Path(spec["restart_out"]).write_bytes(
            f"fake restart for {spec['start_step']}\n".encode("ascii"))
        with Path(spec["latest_npz"]).open("wb") as f:
            np.savez_compressed(f, fake_step=np.array([spec["start_step"]]))
        result = {
            "protocol": "o2xygen-climate-result-v1",
            "start_step": spec["start_step"], "count": spec["count"],
            "native_step": spec["start_step"] + spec["count"],
            "forcing_sha256": spec["forcing_sha256"],
            "latest_npz_sha256": _sha256(spec["latest_npz"]),
            "restart_sha256": _sha256(spec["restart_out"]),
            "stats": {"surface_temperature_k": {"mean": 280.0 + spec["start_step"]}},
        }
        Path(spec["result_path"]).write_text(json.dumps(result), encoding="utf-8")
        return result


def _job(tmp_path, ws=None, runner=None, steps=4, **kwargs):
    ws = ws or _Workspace()
    world = tmp_path / "world.oxygen"
    if not world.exists():
        world.write_bytes(b"test archive sentinel\n")
    runner = runner or FakeRunner(ws)
    job = ClimateJob(ws, world, "Earth", ws.config,
                     runner=runner, segment_steps=steps, **kwargs)
    return job, ws, runner, world


def _append_commit(job, ws, through):
    for seq in range(job.next_seq, through + 1):
        job.after_chunk(_snapshot(ws, seq * job.dt_s))
    job.commit_through(through)


def test_journal_sequence_commit_visibility_and_rollback(tmp_path):
    ws = _Workspace()
    journal = ForcingJournal(tmp_path / "run", anchor_s=0.0, dt_s=60.0,
                             snapshot0=_snapshot(ws, 0.0))
    assert journal.committed_seq == 0
    assert journal.next_seq == 1
    assert journal.frame(0)["snapshot"] == _snapshot(ws, 0.0)

    assert journal.after_chunk(_snapshot(ws, 60.0)) == 1
    assert journal.after_chunk(_snapshot(ws, 120.0, luminosity=9e30)) == 2
    assert journal.next_seq == 3
    assert journal.committed_seq == 0       # both real JSON records are pending
    with pytest.raises(InsufficientCommitted):
        journal.frame(1)

    assert journal.commit_through(1) == 1
    assert journal.frame(1)["seq"] == 1
    assert journal.rollback() == 1
    assert journal.next_seq == 2
    assert journal.latest_seq == 1
    with pytest.raises(InsufficientCommitted):
        journal.frame(2)

    replacement = _snapshot(ws, 120.0, luminosity=4e26, x_offset=12345.0)
    assert journal.after_chunk(replacement) == 2
    journal.commit_through()
    loaded = ForcingJournal(tmp_path / "run", anchor_s=0.0, dt_s=60.0)
    assert loaded.committed_seq == 2
    assert loaded.next_seq == 3
    assert loaded.frame(2)["snapshot"] == replacement
    assert loaded.frame(2)["snapshot"]["bodies"]["Earth"]["p"][0] == \
        replacement["bodies"]["Earth"]["p"][0]
    with pytest.raises(ValueError, match="must exceed"):
        loaded.after_chunk(replacement)
    with pytest.raises(ValueError, match="missing seq"):
        loaded.commit_through(3)


def test_pending_frames_are_invisible_and_missing_frame_waits(tmp_path):
    job, ws, runner, world = _job(tmp_path, steps=4)
    assert not job.run_once()
    assert job.status()["status"] == "waiting"
    assert runner.calls == []

    for seq in range(1, 4):
        job.after_chunk(_snapshot(ws, seq * 60.0))
    assert job.next_seq == 4
    assert not job.run_once()                # all three records still pending
    assert runner.calls == []

    job.commit_through(2)
    assert not job.run_once()                # native step 3 is still absent
    assert job.native_step == 0
    assert job.status()["needed_t_s"] == pytest.approx(180.0)
    assert runner.calls == []

    job.commit_through(3)
    assert job.run_once()
    assert job.native_step == 4
    assert job.consumed_seq == 3
    assert len(runner.calls) == 1
    records = runner.forcing_records[0]
    assert records["header"] == "#O2XYGEN_FORCING_V1 32 64 1 0"
    assert [r[0] for r in records["records"]] == pytest.approx([0, 60, 120, 180])
    assert world.read_bytes() == b"test archive sentinel\n"
    assert ws.state_calls == 1               # worker never polls/advances the WS


def test_successive_segments_use_restart_and_stable_manifest(tmp_path):
    job, ws, runner, _ = _job(tmp_path, steps=2)
    original_hash = job.config_hash
    original_run_dir = job.run_dir
    _append_commit(job, ws, 4)
    ws.speed = 999999.0                     # evolution pacing is not climate input

    assert job.run_once()
    assert job.run_once()
    assert job.native_step == 4
    assert job.consumed_seq == 3
    assert [c["start_step"] for c in runner.calls] == [0, 2]
    assert runner.calls[0]["restart_in"] is None
    assert runner.calls[1]["restart_in"] == runner.calls[0]["restart_out"]
    assert [r["header"] for r in runner.forcing_records] == [
        "#O2XYGEN_FORCING_V1 32 64 1 0",
        "#O2XYGEN_FORCING_V1 32 64 1 2",
    ]

    manifest = json.loads(job.manifest_path.read_text(encoding="utf-8"))
    assert manifest["config_hash"] == original_hash
    assert job.config_hash == original_hash
    assert job.run_dir == original_run_dir
    assert manifest["committed_seq"] == 4
    assert manifest["committed_t_s"] == pytest.approx(240.0)
    assert manifest["native_step"] == 4
    assert manifest["consumed_seq"] == 3
    assert manifest["published_t_s"] == pytest.approx(240.0)
    assert manifest["status"] == "ready"
    assert manifest["error"] is None
    assert manifest["stats"]["completed_segments"] == 2
    assert len(manifest["segments"]) == 2
    for segment in manifest["segments"]:
        forcing = job.run_dir / segment["forcing"]
        restart = job.run_dir / segment["restart"]
        latest = job.run_dir / segment["latest_npz"]
        assert _sha256(forcing) == segment["forcing_sha256"]
        assert _sha256(restart) == segment["restart_sha256"]
        assert _sha256(latest) == segment["latest_npz_sha256"]
    assert job.latest_npz_path.read_bytes() == \
        Path(runner.calls[-1]["latest_npz"]).read_bytes()


def test_interpolation_unwraps_phase_normalizes_axis_and_stars(tmp_path):
    ws = _Workspace()
    left = _snapshot(ws, 0.0, phase=2.0*np.pi-0.2,
                     luminosity=100.0, teff=1000.0)
    right = _snapshot(ws, 120.0, phase=0.2,
                      luminosity=300.0, teff=3000.0)
    mid = _interpolate_snapshot(left, right, 60.0)
    assert mid["spins"]["Earth"]["phase_rad"] % (2.0*np.pi) == pytest.approx(0.0)
    assert np.linalg.norm(mid["spins"]["Earth"]["axis"]) == pytest.approx(1.0)
    assert mid["stars"]["Sun"]["luminosity_w"] == pytest.approx(200.0)
    assert mid["stars"]["Sun"]["teff_k"] == pytest.approx(2000.0)
    assert mid["luminosity_w"]["Sun"] == pytest.approx(200.0)
    p0 = np.array(left["bodies"]["Earth"]["p"])
    p1 = np.array(right["bodies"]["Earth"]["p"])
    assert mid["bodies"]["Earth"]["p"] == pytest.approx((p0+p1)/2.0)

    # Native dt=60 but journal cadence=120: step 3 needs committed seq 2.
    job, ws, runner, _ = _job(tmp_path, ws=ws, steps=4, snapshot0=left)
    job.after_chunk(right)
    job.commit_through(1)
    assert not job.run_once()
    job.after_chunk(_snapshot(ws, 240.0, phase=0.4,
                              luminosity=500.0, teff=5000.0))
    job.commit_through(2)
    assert job.run_once()
    assert job.consumed_seq == 2
    assert runner.calls[0]["journal_view_seq"] == 2
    assert runner.calls[0]["consumed_seq"] == 2
    assert [r[0] for r in runner.forcing_records[0]["records"]] == \
        pytest.approx([0.0, 60.0, 120.0, 180.0])


def test_rollback_drops_uncommitted_future(tmp_path):
    job, ws, runner, _ = _job(tmp_path, steps=2)
    _append_commit(job, ws, 1)
    assert job.run_once()
    assert job.native_step == 2

    job.after_chunk(_snapshot(ws, 120.0))
    job.commit_through(2)
    job.after_chunk(_snapshot(ws, 180.0, luminosity=9e40))
    assert not job.run_once()                # seq 3 is pending: no future leak
    assert len(runner.calls) == 1
    assert job.rollback() == 2
    assert job.next_seq == 3

    job.after_chunk(_snapshot(ws, 180.0, luminosity=3.828e26))
    assert not job.run_once()
    assert len(runner.calls) == 1
    job.commit_through(3)
    assert job.run_once()
    assert job.native_step == 4
    assert len(runner.calls) == 2
    # nlat*nlon mu values precede flux and sw1 in every native record.
    flux_index = 1 + 32 * 64
    for record in runner.forcing_records[-1]["records"]:
        assert record[flux_index] > 0
        assert record[flux_index] < 1e5      # the rolled-back 9e40 W never appears


def test_resume_same_epoch_reuses_restart(tmp_path):
    job, ws, runner, world = _job(tmp_path, steps=2)
    _append_commit(job, ws, 1)
    assert job.run_once()
    first_restart = runner.calls[0]["restart_out"]

    resumed_runner = FakeRunner(ws)
    resumed = ClimateJob(ws, world, "Earth", ws.config,
                         runner=resumed_runner, segment_steps=2)
    assert resumed.state == "waiting"
    assert resumed.native_step == 2
    assert resumed.consumed_seq == 1
    assert resumed.committed_seq == 1
    assert resumed._restart_path == Path(first_restart)
    assert not resumed.run_once()             # next full segment is not committed
    assert resumed_runner.calls == []

    _append_commit(resumed, ws, 3)
    assert resumed.run_once()
    assert resumed.native_step == 4
    assert resumed_runner.calls[0]["start_step"] == 2
    assert resumed_runner.calls[0]["restart_in"] == first_restart
    assert len(json.loads(resumed.manifest_path.read_text())["segments"]) == 2


def test_resume_epoch_mismatch_requires_recovery_without_clobber(tmp_path):
    job, ws, runner, world = _job(tmp_path, steps=2)
    _append_commit(job, ws, 1)
    assert job.run_once()
    before = job.manifest_path.read_bytes()
    bad_runner = FakeRunner(ws)

    different = ClimateJob(ws, world, "Earth", ws.config, runner=bad_runner,
                           segment_steps=2, anchor_s=60.0,
                           snapshot0=_snapshot(ws, 60.0))
    assert different.state == "waiting"
    assert different.run_dir != job.run_dir
    assert different.native_step == 0
    assert job.manifest_path.read_bytes() == before

    ws.system.astro_frame["epoch_jd_tt"] += 100.0
    independent = ClimateJob(ws, world, "Earth", ws.config, runner=bad_runner,
                             segment_steps=2, anchor_s=0.0)
    assert independent.state == "waiting"
    assert independent.run_dir != job.run_dir
    assert independent.native_step == 0
    assert job.manifest_path.read_bytes() == before

    # Restore the original absolute epoch, but explicitly request a different
    # local anchor within it.  That is a resume mismatch, not a new run.
    ws.system.astro_frame["epoch_jd_tt"] -= 100.0 + 60.0 / DAY
    mismatch = ClimateJob(ws, world, "Earth", ws.config, runner=bad_runner,
                          segment_steps=2, anchor_s=60.0,
                          snapshot0=_snapshot(ws, 60.0))
    assert mismatch.state == "recovery_required"
    assert mismatch.status()["status"] == "recovery_required"
    assert "epoch anchor mismatch" in mismatch.error
    assert mismatch.native_step == 2          # old cursor is reported, not reset
    assert not mismatch.run_once()
    assert bad_runner.calls == []
    assert mismatch.manifest_path.read_bytes() == before
    with pytest.raises(RuntimeError, match="recovery"):
        mismatch.after_chunk(_snapshot(ws, 120.0))


def test_runner_error_does_not_advance_and_retry_reuses_segment(tmp_path):
    job, ws, runner, _ = _job(tmp_path, steps=2)
    _append_commit(job, ws, 1)
    runner.fail = True
    assert not job.run_once()
    assert job.state == "error"
    assert "injected native failure" in job.error
    assert job.native_step == 0
    manifest = json.loads(job.manifest_path.read_text(encoding="utf-8"))
    assert manifest["status"] == "error"
    assert manifest["native_step"] == 0
    assert manifest["segments"] == []
    segment_dir = job.run_dir / "segments" / "segment-000000000000"
    forcing_hash = _sha256(segment_dir / "forcing.txt")
    assert "injected native failure" in (segment_dir / "runner.log").read_text()

    runner.fail = False
    job.retry()
    assert job.run_once()
    assert job.native_step == 2
    assert len(runner.calls) == 2
    assert _sha256(segment_dir / "forcing.txt") == forcing_hash
    assert runner.calls[0]["forcing_sha256"] == runner.calls[1]["forcing_sha256"]


def test_async_worker_wakes_only_after_commit(tmp_path):
    job, ws, runner, _ = _job(tmp_path, steps=2)
    job.start()
    job.after_chunk(_snapshot(ws, 60.0))
    time.sleep(0.08)
    assert job.native_step == 0
    assert runner.calls == []
    job.commit_through(1)
    deadline = time.monotonic() + 5.0
    while job.native_step != 2 and time.monotonic() < deadline:
        time.sleep(0.01)
    job.stop()
    assert job.wait(5.0)
    assert job.native_step == 2
    assert len(runner.calls) == 1
    assert ws.lock.depth == 0


def test_finish_allows_real_short_tail_segment(tmp_path):
    job, ws, runner, _ = _job(tmp_path, steps=4)
    _append_commit(job, ws, 1)
    job.finish()
    assert job.run_once()
    assert job.native_step == 1
    assert runner.calls[0]["count"] == 1
    assert not job.run_once()
    assert job.state == "done"


def test_wsl_command_driver_template_and_fake_executor(tmp_path):
    ws = _Workspace()
    commands = []
    native = FakeRunner(ws)

    def executor(command, log_path):
        commands.append(command)
        assert command[:4] == ["wsl", "-d", "Ubuntu", "--"]
        assert command[4].endswith("/.climate-venv/bin/python")
        assert command[5].endswith("/segment_driver.py")
        assert command[6].endswith("/driver_spec.json")
        driver_spec = json.loads((log_path.parent / "driver_spec.json").read_text())
        assert driver_spec["world_path"].startswith("/mnt/")
        assert driver_spec["forcing_path"].startswith("/mnt/")
        assert driver_spec["exoplasim_source"] == "/mnt/d/test3/ExoPlaSim-master"
        # Execute only the fake artifact producer, never the generated driver.
        native.run(log_path.parent / "segment.json", log_path)
        return 0

    runner = WSLRunner(
        exoplasim_source=Path(r"D:\test3\ExoPlaSim-master"), executor=executor)
    job, ws, runner, world = _job(tmp_path, ws=ws, runner=runner, steps=2)
    _append_commit(job, ws, 1)
    assert job.run_once()
    assert job.native_step == 2
    assert len(commands) == 1
    segment_dir = job.run_dir / "segments" / "segment-000000000000"
    driver = (segment_dir / "segment_driver.py").read_text(encoding="utf-8")
    compile(driver, str(segment_dir / "segment_driver.py"), "exec")
    for required in (
            "load_world", "exo.Model", "aquaplanet=True", "fixedorbit=True",
            "radius=host.radius_m / 6371220.0", "gravity=surface_gravity(host)",
            "pressure=config.pressure_pa / 1.0e5",
            "timestep=config.timestep_s / 60.0", "runsteps=count",
            "snapshots=count", "restartfile=spec.get(\"restart_in\")",
            "NFORCING@radmod_namelist", "FORCING_FILE@radmod_namelist",
            "N_RUN_YEARS@plasim_namelist", "N_RUN_MONTHS@plasim_namelist",
            "N_RUN_DAYS@plasim_namelist",
            "postprocess=False, crashifbroken=False", "model.postprocess",
            "atomic_copy(processed, latest_npz)", "atomic_copy(raw_restart, restart_out)"):
        assert required in driver
    assert world.read_bytes() == b"test archive sentinel\n"


def test_windows_path_conversion_and_default_segment_size(tmp_path):
    assert windows_to_wsl_path(r"D:\test3\o2xygen\worlds\a b.oxygen") == \
        "/mnt/d/test3/o2xygen/worlds/a b.oxygen"
    assert windows_to_wsl_path(r"C:\Temp\Ω\forcing.txt") == \
        "/mnt/c/Temp/Ω/forcing.txt"
    job, _, _, _ = _job(tmp_path, steps=None)
    assert job.segment_steps == 48


def test_native_runner_uses_windows_paths_and_single_process(tmp_path):
    from climate_worker import NativeRunner
    ws = _Workspace()
    native = FakeRunner(ws)
    python = tmp_path / ".climate-venv-win" / "Scripts" / "python.exe"

    def executor(command, log_path):
        assert command[0] == str(python)
        assert command[1].endswith("segment_driver.py")
        spec = json.loads((log_path.parent / "driver_spec.json").read_text())
        assert spec["ncpus"] == 1
        assert spec["world_path"] == str(world)
        assert spec["forcing_path"] == str(log_path.parent / "forcing.txt")
        native.run(log_path.parent / "segment.json", log_path)
        return 0

    runner = NativeRunner(python_path=python, executor=executor)
    job, ws, runner, world = _job(tmp_path, ws=ws, runner=runner, steps=2)
    _append_commit(job, ws, 1)
    assert job.run_once()
    assert job.native_step == 2
