"""Evolution job (推演): irreversible forward simulation of a world.

A saving job snapshots the CURRENT state when it naturally completes or is
paused.  Each snapshot becomes the world's new initial conditions
(pos0/vel0), with stellar age0 advanced by elapsed sim-years, so a reloaded
world reproduces the same physical system at its new epoch.  Cancelling keeps
the pause save; cancelling or failing never writes a save itself.
"""
from __future__ import annotations

import math
import threading
import time
from pathlib import Path

from o2xygen.constants import DAY
from o2xygen import world as world_mod

WALL_CHUNK_S = 0.4          # target wall time per outer iteration
# Per-LOCK-HOLD step budget: one integration chunk must never hold the
# workspace lock long enough to starve interactive requests (measured
# 2026-11-15: a ~2.4M-step chunk locked the API out for ~7 s at high speed).
# Speeds above ~CHUNK/dt are CPU-bound and simply run at this rate.
CHUNK_STEP_BUDGET = 200_000


class EvolutionJob:
    """One evolution session. Control rules (user spec):
      - duration (最大推演时长) is FIXED once started;
      - pausing is always allowed;
      - cancel and speed change are allowed ONLY while paused."""

    def __init__(self, ws, world_path, duration_days: float,
                 speed_days_per_s: float, save_enabled: bool = True):
        if type(save_enabled) is not bool:
            raise TypeError("save_enabled must be a bool")
        duration_days = float(duration_days)
        speed_days_per_s = float(speed_days_per_s)
        if not math.isfinite(duration_days) or duration_days <= 0.0:
            raise ValueError("duration_days must be finite and positive")
        if (not math.isfinite(speed_days_per_s) or
                not (speed_days_per_s > 0.0 or speed_days_per_s == -1.0)):
            raise ValueError("speed_days_per_s must be finite, positive, or -1")
        self.ws = ws
        self.world_path = Path(world_path)
        t0_days = ws.sim.t_s / DAY
        self.start_days = t0_days
        self.end_days = t0_days + duration_days
        if not math.isfinite(self.end_days):
            raise ValueError("evolution end time must be finite")
        self.done_days = t0_days
        self.speed = speed_days_per_s
        self.save_enabled = save_enabled
        self._expected_days = t0_days   # absolute clock the job expects;
        self.state = "running"          # running | paused | done | cancelled | error
        self.error: str | None = None
        self._ctl = threading.Lock()
        self._thread: threading.Thread | None = None

    # ------------------------------------------------------------- control
    def pause(self):
        # _ctl is held across each integration chunk.  Acquiring it here is
        # therefore also the handshake that the worker can no longer advance:
        # once paused, the synchronous save finishes before pause() returns.
        with self._ctl:
            if self.state == "running":
                self.state = "paused"
                if self.save_enabled:
                    try:
                        with self.ws.lock:
                            self._save()
                    except Exception as exc:
                        # A paused-looking job with a failed save would invite
                        # cancel/reload and silently discard the in-memory epoch.
                        self.error = f"pause save failed: {exc}"
                        self.state = "error"
                        raise

    def resume(self):
        with self._ctl:
            if self.state == "paused":
                self.state = "running"

    def cancel(self):
        # only a PAUSED evolution may be cancelled outright (user spec)
        with self._ctl:
            if self.state == "paused":
                self.state = "cancelled"

    def set_speed(self, speed_days_per_s: float):
        with self._ctl:
            if (self.state == "paused" and math.isfinite(speed_days_per_s) and
                    (speed_days_per_s > 0 or speed_days_per_s == -1)):
                self.speed = float(speed_days_per_s)

    @property
    def active(self) -> bool:
        return self.state in ("running", "paused")

    @property
    def progress(self) -> float:
        span = self.end_days - self.start_days
        return 0.0 if span <= 0 else min(1.0, (self.done_days - self.start_days) / span)

    def status(self) -> dict:
        return {"state": self.state, "progress": self.progress,
                "start_days": self.start_days, "done_days": self.done_days,
                "end_days": self.end_days, "speed": self.speed,
                "save_enabled": self.save_enabled,
                "world": self.world_path.stem, "error": self.error}

    # --------------------------------------------------------------- run
    def start(self) -> threading.Thread:
        self._thread = threading.Thread(target=self._run, daemon=True,
                                        name="o2xygen-evolution")
        self._thread.start()
        return self._thread

    def wait(self, timeout: float | None = None) -> bool:
        if self._thread:
            self._thread.join(timeout)
            return not self._thread.is_alive()
        return True

    def _run(self):
        ws = self.ws
        chunk_days = CHUNK_STEP_BUDGET * ws.sim.dt_s / DAY
        last_wall = time.monotonic()
        self._debt_days = 0.0
        try:
            while True:
                sleep_s = None
                # Holding _ctl through a chunk gives pause() a synchronous
                # happens-before boundary: after pause acquires _ctl, no old
                # chunk is still running and no new one can start.
                with self._ctl:
                    st = self.state
                    now = time.monotonic()
                    wall_dt = now - last_wall
                    last_wall = now
                    if st in ("cancelled", "error"):
                        break
                    if st == "paused":
                        sleep_s = 0.05
                    else:
                        sim_now = ws.sim.t_s / DAY
                        if sim_now >= self.end_days:
                            if self.save_enabled:
                                with ws.lock:
                                    self._save()  # one natural-completion save
                            self.state = "done"
                            break
                        if self.speed == -1:
                            # Full-speed sentinel: no wall-clock debt and no
                            # client-smoothness cap, only the per-lock budget.
                            self._debt_days = 0.0
                            owe_days = min(chunk_days, self.end_days - sim_now)
                        else:
                            # DEBT-BASED pacing: accrue sim-time debt at
                            # exactly the configured speed per REAL wall
                            # second, then integrate what is owed (bounded by
                            # the step budget per lock hold).
                            self._debt_days += self.speed * wall_dt
                            owe_days = min(self._debt_days, chunk_days,
                                           self.end_days - sim_now)
                        if owe_days <= 1e-9:
                            sleep_s = 0.01
                        else:
                            with ws.lock:
                                # Another caller holding the lock between our
                                # chunks can advance or rewind the shared
                                # integrator.  Abort loudly without saving.
                                actual_days = ws.sim.t_s / DAY
                                drift = actual_days - self._expected_days
                                if abs(drift) > max(1.0, owe_days):
                                    raise RuntimeError(
                                        f"sim clock moved externally by {drift:.3g} d "
                                        "(a query is mutating the live integrator); "
                                        "evolution aborted, disk save kept")
                                t_from = ws.sim.t_s
                                t_to = t_from + owe_days * DAY
                                ws._evolve_between(t_from, t_to, record=False)
                                ws.sim.integrate_to(t_to, record_checkpoints=False)
                                self._expected_days = t_to / DAY
                                if self.speed != -1:
                                    self._debt_days -= owe_days
                            self.done_days = ws.sim.t_s / DAY
                            if self.speed == -1:
                                sleep_s = 0.0  # yield without pacing the job
                if sleep_s is not None:
                    time.sleep(sleep_s)
        except Exception as e:                # pragma: no cover
            self.error = str(e)
            with self._ctl:
                self.state = "error"

    def _save(self):
        snap = self.ws.snapshot_for_save()
        world_mod.save_world(snap, self.world_path)
