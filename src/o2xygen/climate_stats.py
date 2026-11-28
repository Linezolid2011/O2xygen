"""Bookkeeping diagnostics for completed native ExoPlaSim segments.

The statistical bins in this module are durations in *seconds*.  They are not
calendar months or physical/Keplerian years.  A segment summary represents its
completed native interval; overlaps are duration-weighted into fixed bins.

This module deliberately does not diagnose physical climate equilibrium.  Its
optional labels are a small, simplified Koppen-like reference based only on
bin-mean surface temperature and precipitation, not a full Koppen classifier.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
import math
from numbers import Real
from typing import Any

import numpy as np

from .climate import climate_grid
from .constants import DAY


DEFAULT_BIN_S = 30.0 * DAY
DEFAULT_WINDOW_BINS = 12


def _finite_tree(value: Any, path: str) -> None:
    """Reject non-finite numeric input before any mean or integral is formed."""
    if isinstance(value, Mapping):
        for key, item in value.items():
            _finite_tree(item, f"{path}.{key}")
        return
    if isinstance(value, np.ndarray):
        if np.issubdtype(value.dtype, np.number) and not np.all(np.isfinite(value)):
            raise ValueError(f"non-finite value in {path}")
        return
    if isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _finite_tree(item, f"{path}[{index}]")
        return
    if isinstance(value, Real) and not math.isfinite(float(value)):
        raise ValueError(f"non-finite value in {path}")


def _positive_int(value: Any, name: str, *, allow_zero: bool = False) -> int:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be an integer")
    try:
        result = int(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be an integer") from exc
    try:
        exact = float(value) == result
    except (TypeError, ValueError, OverflowError):
        exact = False
    if not exact or result < (0 if allow_zero else 1):
        qualifier = "non-negative" if allow_zero else "positive"
        raise ValueError(f"{name} must be a {qualifier} integer")
    return result


def _stat_mean(stats: Mapping[str, Any], *names: str) -> float | None:
    for name in names:
        if name not in stats or stats[name] is None:
            continue
        value = stats[name]
        if isinstance(value, Mapping):
            if "mean" not in value or value["mean"] is None:
                continue
            value = value["mean"]
        try:
            result = float(value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"invalid statistic {name}.mean") from exc
        if not math.isfinite(result):
            raise ValueError(f"non-finite statistic {name}.mean")
        return result
    return None


def _grid_mean(field: np.ndarray, grid: Mapping[str, Any]) -> float:
    """Scalar mean with the same Gaussian weights as climate_io.area_mean.

    This local scalar form avoids climate_io.area_mean's NumPy 2 broadcasting
    issue for two-dimensional fields without changing that existing module.
    """
    values = np.asarray(field, dtype=float)
    weights = np.asarray(grid["gaussian_weights"], dtype=float)
    if values.shape[-2] != len(weights):
        raise ValueError("last two axes must be native latitude/longitude")
    return float(np.sum(values * weights[:, None])
                 / (2.0 * grid["nlon"]))


def _native_field(data: Mapping[str, Any], name: str,
                  shape: tuple[int, int]) -> np.ndarray | None:
    if name not in data or data[name] is None:
        return None
    array = np.asarray(data[name], dtype=float)
    if array.ndim < 2 or (array.ndim > 2 and array.shape[0] < 1):
        raise ValueError(f"{name} has no native latitude/longitude field")
    field = array if array.ndim == 2 else array[-1]
    if field.shape != shape:
        raise ValueError(f"{name} must end with native grid shape {shape}")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"non-finite value in data.{name}")
    return np.array(field, dtype=float, copy=True)


class ClimateDiagnostics:
    """Accumulate an ordered, contiguous sequence of completed native segments.

    Parameters
    ----------
    segments:
        Optional iterable of mappings containing ``start_step``, ``count``,
        ``dt_s`` and either worker-style ``stats`` or native NPZ ``data``.
    bin_s:
        Fixed statistical bin duration, default 30 * 86400 seconds.
    window_bins:
        Number of complete bins in the rolling window, default 12.
    resolution:
        Native climate grid, default T21 (32 north-to-south latitudes, 64 lon).

    Worker ``stats`` contain scalar area means, so they support coverage, energy
    and water diagnostics but deliberately do not support per-cell labels.
    Native ``data`` additionally enables per-cell simplified classification.
    ``evap`` is optional; missing evaporation makes net water unavailable and is
    never interpreted as zero.
    """

    def __init__(self, segments: Iterable[Mapping[str, Any]] | None = None, *,
                 bin_s: float = DEFAULT_BIN_S,
                 window_bins: int = DEFAULT_WINDOW_BINS,
                 resolution: str = "T21",
                 energy_tolerance_wm2_per_window: float = 0.1):
        self.bin_s = float(bin_s)
        self.window_bins = _positive_int(window_bins, "window_bins")
        self.energy_tolerance = float(energy_tolerance_wm2_per_window)
        if not math.isfinite(self.bin_s) or self.bin_s <= 0:
            raise ValueError("bin_s must be a finite positive duration in seconds")
        if not math.isfinite(self.energy_tolerance) or self.energy_tolerance < 0:
            raise ValueError("energy tolerance must be finite and non-negative")
        self.grid = climate_grid(resolution)
        self._shape = (self.grid["nlat"], self.grid["nlon"])
        self._segments: list[dict[str, Any]] = []
        self._dt_s: float | None = None
        self._origin_s: float | None = None
        if segments is not None:
            for segment in segments:
                self.add_segment(segment)

    @property
    def covered_s(self) -> float:
        return float(sum(segment["duration_s"] for segment in self._segments))

    @property
    def complete_bins(self) -> int:
        if not self._segments:
            return 0
        ratio = self.covered_s / self.bin_s
        nearest = round(ratio)
        if math.isclose(ratio, nearest, rel_tol=0.0, abs_tol=1e-10):
            return int(nearest)
        return int(math.floor(ratio))

    @property
    def window_s(self) -> float:
        return self.bin_s * self.window_bins

    @property
    def latest_segment(self) -> dict[str, Any] | None:
        if not self._segments:
            return None
        segment = self._segments[-1]
        return {key: segment[key] for key in (
            "start_step", "end_step", "end_step_exclusive", "count", "dt_s",
            "start_s", "end_s", "duration_s")}

    def add_segment(self, segment: Mapping[str, Any] | None = None, *,
                    start_step: Any = None, count: Any = None,
                    dt_s: Any = None, stats: Mapping[str, Any] | None = None,
                    data: Mapping[str, Any] | None = None) -> dict[str, Any]:
        """Validate and append one segment, returning its latest range metadata.

        Either pass a single metadata mapping or use keyword arguments.  Native
        steps must be contiguous and use one fixed timestep.  A non-zero first
        ``start_step`` is allowed and becomes the statistical time origin.
        """
        if segment is not None:
            if any(value is not None for value in
                   (start_step, count, dt_s, stats, data)):
                raise ValueError("pass either a segment mapping or keyword fields")
            if not isinstance(segment, Mapping):
                raise TypeError("segment must be a mapping")
            start_step = segment.get("start_step")
            count = segment.get("count")
            dt_s = segment.get("dt_s")
            stats = segment.get("stats")
            data = segment.get("data")
        start = _positive_int(start_step, "start_step", allow_zero=True)
        amount = _positive_int(count, "count")
        try:
            step_s = float(dt_s)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("dt_s must be a finite positive number") from exc
        if not math.isfinite(step_s) or step_s <= 0:
            raise ValueError("dt_s must be a finite positive number")
        if stats is not None and data is not None:
            raise ValueError("provide stats or data, not both")
        if stats is not None and not isinstance(stats, Mapping):
            raise TypeError("stats must be a mapping")
        if data is not None and not isinstance(data, Mapping):
            raise TypeError("data must be a mapping")
        if stats is not None:
            _finite_tree(stats, "stats")
        if data is not None:
            _finite_tree(data, "data")

        if self._segments:
            expected = self._segments[-1]["end_step_exclusive"]
            if start != expected:
                raise ValueError(
                    f"non-contiguous native segment: expected start_step {expected}")
            if not math.isclose(step_s, self._dt_s, rel_tol=0.0, abs_tol=1e-12):
                raise ValueError("all native segments must use the same dt_s")
        else:
            self._dt_s = step_s
            self._origin_s = start * step_s

        normalized: dict[str, Any] = {
            "start_step": start,
            "end_step": start + amount - 1,
            "end_step_exclusive": start + amount,
            "count": amount,
            "dt_s": step_s,
            "start_s": start * step_s,
            "end_s": (start + amount) * step_s,
            "duration_s": amount * step_s,
            "temperature_k": None,
            "ntr_wm2": None,
            "precipitation_mm_day": None,
            "evaporation_mm_day": None,
            "temperature_grid": None,
            "precipitation_grid": None,
        }
        if data is not None:
            self._consume_data(normalized, data)
        elif stats is not None:
            self._consume_stats(normalized, stats)
        self._segments.append(normalized)
        return self.latest_segment.copy()

    def _consume_stats(self, output: dict[str, Any],
                       stats: Mapping[str, Any]) -> None:
        output["temperature_k"] = _stat_mean(
            stats, "surface_temperature_k", "temperature_k", "ts_k")
        output["ntr_wm2"] = _stat_mean(
            stats, "net_top_radiation_wm2", "toa_ntr_wm2", "ntr_wm2")
        output["precipitation_mm_day"] = _stat_mean(
            stats, "precipitation_mm_day", "pr_mm_day")
        evap_mm_day = _stat_mean(
            stats, "evaporation_mm_day", "evap_mm_day")
        if evap_mm_day is not None:
            output["evaporation_mm_day"] = evap_mm_day
        else:
            evap_m_s = _stat_mean(stats, "evaporation_m_s", "evap_m_s")
            if evap_m_s is not None:
                output["evaporation_mm_day"] = evap_m_s * DAY * 1000.0

    def _consume_data(self, output: dict[str, Any],
                      data: Mapping[str, Any]) -> None:
        for coordinate in ("lat", "lon"):
            if coordinate in data:
                values = np.asarray(data[coordinate], dtype=float)
                expected = self.grid["nlat"] if coordinate == "lat" \
                    else self.grid["nlon"]
                if values.ndim != 1 or len(values) != expected \
                        or not np.all(np.isfinite(values)):
                    raise ValueError(f"data.{coordinate} is not the native grid")
        fields = {name: _native_field(data, name, self._shape)
                  for name in ("ts", "ntr", "pr", "evap")}
        if fields["ts"] is not None:
            output["temperature_k"] = _grid_mean(fields["ts"], self.grid)
            output["temperature_grid"] = fields["ts"]
        if fields["ntr"] is not None:
            output["ntr_wm2"] = _grid_mean(fields["ntr"], self.grid)
        if fields["pr"] is not None:
            # Native pr is liquid-water-equivalent m/s: m -> mm is x1000.
            output["precipitation_mm_day"] = \
                _grid_mean(fields["pr"], self.grid) * DAY * 1000.0
            output["precipitation_grid"] = fields["pr"] * DAY * 1000.0
        if fields["evap"] is not None:
            output["evaporation_mm_day"] = \
                _grid_mean(fields["evap"], self.grid) * DAY * 1000.0

    def _build_bins(self) -> list[dict[str, Any]]:
        count = max(1, int(math.ceil(self.covered_s / self.bin_s))) \
            if self._segments else 0
        bins: list[dict[str, Any]] = []
        for index in range(count):
            bins.append({
                "index": index,
                "start_s": index * self.bin_s,
                "end_s": (index + 1) * self.bin_s,
                "coverage_s": 0.0,
                "temperature_sum": 0.0, "temperature_weight": 0.0,
                "ntr_sum": 0.0, "ntr_weight": 0.0,
                "precipitation_sum": 0.0, "precipitation_weight": 0.0,
                "water_sum": 0.0, "water_weight": 0.0,
                "temperature_grid_sum": np.zeros(self._shape),
                "temperature_grid_weight": 0.0,
                "precipitation_grid_sum": np.zeros(self._shape),
                "precipitation_grid_weight": 0.0,
            })
        if not self._segments:
            return bins
        origin = self._origin_s
        for segment in self._segments:
            relative_start = segment["start_s"] - origin
            relative_end = segment["end_s"] - origin
            first = max(0, int(math.floor(relative_start / self.bin_s)))
            last = min(len(bins) - 1,
                       int(math.ceil(relative_end / self.bin_s)) - 1)
            for index in range(first, last + 1):
                item = bins[index]
                overlap = max(0.0, min(relative_end, item["end_s"])
                              - max(relative_start, item["start_s"]))
                if overlap <= 0:
                    continue
                item["coverage_s"] += overlap
                for source, prefix in (
                        ("temperature_k", "temperature"),
                        ("ntr_wm2", "ntr"),
                        ("precipitation_mm_day", "precipitation")):
                    value = segment[source]
                    if value is not None:
                        item[f"{prefix}_sum"] += value * overlap
                        item[f"{prefix}_weight"] += overlap
                pr = segment["precipitation_mm_day"]
                evap = segment["evaporation_mm_day"]
                if pr is not None and evap is not None:
                    item["water_sum"] += (pr - evap) * overlap
                    item["water_weight"] += overlap
                for source, prefix in (
                        ("temperature_grid", "temperature_grid"),
                        ("precipitation_grid", "precipitation_grid")):
                    value = segment[source]
                    if value is not None:
                        item[f"{prefix}_sum"] += value * overlap
                        item[f"{prefix}_weight"] += overlap
        return bins

    @staticmethod
    def _is_full(weight: float, coverage: float) -> bool:
        return coverage > 0 and math.isclose(
            weight, coverage, rel_tol=0.0, abs_tol=max(1e-9, coverage * 1e-10))

    @classmethod
    def _weighted_mean(cls, item: Mapping[str, Any], prefix: str) -> float | None:
        weight = item[f"{prefix}_weight"]
        return item[f"{prefix}_sum"] / weight if weight > 0 else None

    def _public_bin(self, item: Mapping[str, Any]) -> dict[str, Any]:
        coverage = item["coverage_s"]
        water_mean = self._weighted_mean(item, "water")
        return {
            "index": item["index"],
            "start_s": item["start_s"],
            "end_s": item["end_s"],
            "coverage_s": coverage,
            "complete": math.isclose(coverage, self.bin_s, rel_tol=0.0,
                                     abs_tol=max(1e-9, self.bin_s * 1e-10)),
            "temperature_k": self._weighted_mean(item, "temperature"),
            "temperature_complete": self._is_full(
                item["temperature_weight"], coverage),
            "ntr_area_mean_wm2": self._weighted_mean(item, "ntr"),
            "ntr_complete": self._is_full(item["ntr_weight"], coverage),
            "precipitation_mm_day": self._weighted_mean(item, "precipitation"),
            "precipitation_complete": self._is_full(
                item["precipitation_weight"], coverage),
            "net_water_mm_day": water_mean,
            "net_water_complete": self._is_full(item["water_weight"], coverage),
            "water_integral_mm": (item["water_sum"] / DAY
                                  if item["water_weight"] > 0 else None),
        }

    def _fit_drift(self, points: list[tuple[int, float]]) -> dict[str, Any]:
        result: dict[str, Any] = {
            "available": False,
            "sample_count": len(points),
            "sample_bins": [index for index, _ in points],
            "slope_wm2_per_s": None,
            "drift_wm2_per_window": None,
            "total_drift_wm2": None,
            "fitted_span_s": None,
            "reason": None,
        }
        if len(points) < 2:
            result["reason"] = \
                "at least two complete bins with finite TOA ntr are required"
            return result
        # Bin centers are measured in seconds from the statistical origin.
        centers = np.asarray([(index + 0.5) * self.bin_s
                              for index, _ in points], dtype=float)
        values = np.asarray([value for _, value in points], dtype=float)
        if not np.all(np.isfinite(values)):
            raise ValueError("non-finite TOA ntr reached drift regression")
        x = centers - centers.mean()
        y = values - values.mean()
        denominator = float(x @ x)
        if not math.isfinite(denominator) or denominator <= 0:
            result["reason"] = "TOA drift regression has degenerate sample times"
            return result
        slope = float((x @ y) / denominator)
        span = float(centers[-1] - centers[0])
        result.update({
            "available": True,
            "slope_wm2_per_s": slope,
            "drift_wm2_per_window": slope * self.window_s,
            "total_drift_wm2": slope * span,
            "fitted_span_s": span,
            "reason": None,
        })
        return result

    @staticmethod
    def _water_segment(segment: Mapping[str, Any]) -> dict[str, Any]:
        pr = segment["precipitation_mm_day"]
        evap = segment["evaporation_mm_day"]
        net = pr - evap if pr is not None and evap is not None else None
        missing = []
        if pr is None:
            missing.append("pr")
        if evap is None:
            missing.append("evap")
        return {
            "start_step": segment["start_step"],
            "end_step": segment["end_step"],
            "duration_s": segment["duration_s"],
            "precipitation_mm_day": pr,
            "evaporation_mm_day": evap,
            "net_mm_day": net,
            "integral_mm": (net * segment["duration_s"] / DAY
                            if net is not None else None),
            "status": "available" if net is not None else "unavailable",
            "reason": (None if net is not None else
                       f"missing {', '.join(missing)}; missing evap is not zero"),
        }

    def _classification(self, bins: list[dict[str, Any]], *,
                        complete_bins: int, classification_ready: bool,
                        reason: str | None) -> dict[str, Any]:
        unavailable = {
            "available": False,
            "scheme": "simplified_koppen_like",
            "full_koppen": False,
            "dominant_label": None,
            "dominant_area_fraction": None,
            "label_areas": {},
            "grid_labels": None,
            "reason": reason,
            "equilibrium_implied": False,
        }
        if not classification_ready:
            return unavailable
        selected = bins[complete_bins - self.window_bins:complete_bins]
        temperature = np.stack([
            item["temperature_grid_sum"] / item["temperature_grid_weight"]
            for item in selected])
        precipitation = np.stack([
            item["precipitation_grid_sum"] / item["precipitation_grid_weight"]
            for item in selected])
        if not np.all(np.isfinite(temperature)) \
                or not np.all(np.isfinite(precipitation)):
            raise ValueError("non-finite per-cell climate statistic")
        mean_c = temperature.mean(axis=0) - 273.15
        coldest_c = temperature.min(axis=0) - 273.15
        warmest_c = temperature.max(axis=0) - 273.15
        mean_pr = precipitation.mean(axis=0)

        # Broad first-letter analogues only.  The aridity reference is the
        # simplified P_360 < 20*(T_C+14) rule, with no seasonal correction.
        # P_360 is precipitation rate * 360 reference days, NOT a model year.
        labels = np.full(self._shape, "C_like", dtype="U7")
        labels[coldest_c >= 18.0] = "A_like"
        labels[coldest_c < 0.0] = "D_like"
        labels[warmest_c < 10.0] = "E_like"
        arid = mean_pr * 360.0 < np.maximum(0.0, 20.0 * (mean_c + 14.0))
        labels[arid & (warmest_c >= 10.0)] = "B_like"

        lat_weights = np.asarray(self.grid["gaussian_weights"], dtype=float)
        cell_weights = np.broadcast_to(
            (lat_weights / (2.0 * self.grid["nlon"]))[:, None], self._shape)
        areas = {label: float(cell_weights[labels == label].sum())
                 for label in sorted(set(labels.ravel()))}
        dominant = max(areas, key=areas.get)
        return {
            "available": True,
            "scheme": "simplified_koppen_like",
            "full_koppen": False,
            "dominant_label": dominant,
            "dominant_area_fraction": areas[dominant],
            "label_areas": areas,
            "grid_labels": labels.tolist(),
            "reason": None,
            "method": (f"{self.window_bins}-bin thermal range and precipitation "
                       "aridity reference; no seasonal/monthly Koppen subtypes"),
            "reference_note": ("simplified Koppen-like labels only; not full Koppen; "
                               "statistical bins are not physical months or years"),
            "equilibrium_implied": False,
            "window_temperature_area_mean_k": _grid_mean(
                temperature.mean(axis=0), self.grid),
            "window_precipitation_area_mean_mm_day": _grid_mean(
                mean_pr, self.grid),
        }

    def report(self) -> dict[str, Any]:
        """Return JSON-safe diagnostics for the current committed prefix."""
        internal = self._build_bins()
        bins = [self._public_bin(item) for item in internal]
        complete = self.complete_bins
        window_ready = complete >= self.window_bins
        window_start = max(0, complete - self.window_bins)
        selected = bins[window_start:complete] if window_ready else []
        data_ready = window_ready and all(
            item["temperature_complete"] and item["precipitation_complete"]
            for item in selected)
        grid_ready = window_ready and all(
            self._is_full(item["temperature_grid_weight"], item["coverage_s"])
            and self._is_full(item["precipitation_grid_weight"], item["coverage_s"])
            for item in internal[window_start:complete])
        classification_ready = data_ready and grid_ready
        if not window_ready:
            readiness_reason = (
                f"rolling window requires {self.window_bins} complete bins; "
                f"only {complete} are covered")
        elif not data_ready:
            readiness_reason = \
                "rolling window lacks complete temperature/precipitation samples"
        elif not grid_ready:
            readiness_reason = (
                "per-grid temperature and precipitation are required; scalar "
                "segment summaries support diagnostics but not classification")
        else:
            readiness_reason = None

        all_points = [(item["index"], item["ntr_area_mean_wm2"])
                      for item in bins
                      if item["complete"] and item["ntr_complete"]]
        window_points = [(index, value) for index, value in all_points
                         if index >= max(0, complete - self.window_bins)]
        total_fit = self._fit_drift(all_points)
        window_fit = self._fit_drift(window_points)
        energy_converged: bool | None = None
        if window_ready and len(window_points) == self.window_bins \
                and window_fit["available"]:
            energy_converged = (abs(window_fit["drift_wm2_per_window"])
                                <= self.energy_tolerance)
        energy_reason = window_fit["reason"]
        if not window_ready and energy_reason is None:
            energy_reason = "full rolling window is required for energy convergence"
        elif window_ready and len(window_points) < self.window_bins \
                and energy_reason is None:
            energy_reason = (
                "energy convergence is unavailable: rolling window has only "
                f"{len(window_points)} of {self.window_bins} complete TOA ntr bins")
        energy = {
            "available": window_fit["available"],
            "sample_count": window_fit["sample_count"],
            "sample_bins": window_fit["sample_bins"],
            "slope_wm2_per_s": window_fit["slope_wm2_per_s"],
            "drift_wm2_per_window": window_fit["drift_wm2_per_window"],
            "total_drift_wm2": total_fit["total_drift_wm2"],
            "total_sample_count": total_fit["sample_count"],
            "total_sample_bins": total_fit["sample_bins"],
            "total_fitted_span_s": total_fit["fitted_span_s"],
            "total_reason": total_fit["reason"],
            "energy_converged": energy_converged,
            "tolerance_wm2_per_window": self.energy_tolerance,
            "reason": energy_reason,
            "method": ("ordinary least squares over complete-bin TOA area means "
                       "at bin-center times in seconds; total drift uses all "
                       "complete-bin samples and their fitted center-time span"),
            "equilibrium_implied": False,
        }

        segment_water = [self._water_segment(item) for item in self._segments]
        selected_water = selected
        water_complete = window_ready and all(
            item["net_water_complete"] for item in selected_water)
        water_mean = None
        window_integral = None
        if water_complete:
            window_integral = float(sum(
                item["water_integral_mm"] for item in selected_water))
            water_mean = window_integral * DAY / self.window_s
        covered_values = [item["integral_mm"] for item in segment_water]
        covered_integral = (float(sum(covered_values))
                            if covered_values and all(
                                value is not None for value in covered_values)
                            else None)
        covered_mean = (covered_integral * DAY / self.covered_s
                        if covered_integral is not None and self.covered_s > 0
                        else None)
        precipitation_ready = window_ready and all(
            item["precipitation_complete"] for item in selected_water)
        precipitation_integral = (float(sum(
            item["precipitation_mm_day"] * self.bin_s / DAY
            for item in selected_water)) if precipitation_ready else None)
        if water_complete:
            water_reason = None
        elif any(item["status"] == "unavailable" for item in segment_water):
            water_reason = ("net water is unavailable where pr or evap is missing; "
                            "evap is never filled with zero")
        elif not window_ready:
            water_reason = "a complete rolling window is required for window water totals"
        else:
            water_reason = "rolling window has incomplete pr/evap coverage"
        water = {
            "status": "available" if water_complete else "unavailable",
            "available": water_complete,
            "mean_mm_day": water_mean,
            "window_integral_mm": window_integral,
            "covered_mean_mm_day": covered_mean,
            "covered_integral_mm": covered_integral,
            "segment_integrals_mm": [item["integral_mm"]
                                     for item in segment_water],
            "segments": segment_water,
            "precipitation_mean_mm_day": (
                precipitation_integral * DAY / self.window_s
                if precipitation_integral is not None else None),
            "precipitation_window_integral_mm": precipitation_integral,
            "reason": water_reason,
            "formula": "area_mean(pr - evap), integrated over native seconds",
        }

        classification = self._classification(
            internal, complete_bins=complete,
            classification_ready=classification_ready,
            reason=readiness_reason)
        equilibrium = {
            "available": False,
            "value": None,
            "reason": ("physical climate equilibrium is not inferred from coverage, "
                       "energy convergence, or simplified classification"),
        }
        coverage = {
            "covered_s": self.covered_s,
            "statistics_bin_s": self.bin_s,
            "rolling_window_bins": self.window_bins,
            "rolling_window_s": self.window_s,
            "window_coverage_fraction": min(1.0, self.covered_s / self.window_s),
            "complete_bins": complete,
            "complete_window_bins": min(complete, self.window_bins),
            "latest_segment": self.latest_segment,
            "origin_step": (self._segments[0]["start_step"]
                            if self._segments else None),
            "origin_s": self._origin_s,
            "time_unit": "seconds",
            "bins_are_physical_years": False,
        }
        return {
            "coverage": coverage,
            "readiness": {
                "ready": classification_ready,
                "window_ready": window_ready,
                "data_ready": data_ready,
                "classification_ready": classification_ready,
                "reason": readiness_reason,
            },
            "energy": energy,
            "energy_converged": energy_converged,
            "water": water,
            "climate_equilibrium": equilibrium,
            "classification": classification,
            "bins": bins,
        }

    # Readable aliases for callers using different diagnostic terminology.
    diagnose = report
    summary = report


def diagnose_segments(segments: Iterable[Mapping[str, Any]], **kwargs: Any) -> dict:
    """One-shot convenience wrapper around :class:`ClimateDiagnostics`."""
    return ClimateDiagnostics(segments, **kwargs).report()


__all__ = ["ClimateDiagnostics", "DEFAULT_BIN_S", "DEFAULT_WINDOW_BINS",
           "diagnose_segments"]
