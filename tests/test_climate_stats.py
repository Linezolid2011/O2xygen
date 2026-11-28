"""Synthetic bookkeeping tests; no native ExoPlaSim output is used."""
from __future__ import annotations

import json

import numpy as np
import pytest

from o2xygen.climate import climate_grid
from o2xygen.climate_stats import ClimateDiagnostics, diagnose_segments
from o2xygen.constants import DAY


def _stats(*, ntr=0.0, temperature=280.0, pr=3.0, evap=1.0):
    result = {
        "surface_temperature_k": {"mean": temperature},
        "net_top_radiation_wm2": {"mean": ntr},
        "precipitation_mm_day": {"mean": pr},
    }
    if evap is not None:
        result["evaporation_mm_day"] = {"mean": evap}
    return result


def _segment(start, *, count=1, dt=100.0, stats=None, data=None):
    return {"start_step": start, "count": count, "dt_s": dt,
            "stats": _stats() if stats is None and data is None else stats,
            "data": data}


def _data(*, ntr=0.0, temperature=300.0, pr_mm_day=5.0,
          evap_mm_day=1.0):
    grid = climate_grid("T21")
    shape = (1, grid["nlat"], grid["nlon"])
    result = {
        "lat": grid["lat_deg"].copy(),
        "lon": grid["lon_deg"].copy(),
        "ts": np.full(shape, temperature),
        "ntr": np.full(shape, ntr),
        "pr": np.full(shape, pr_mm_day / (DAY * 1000.0)),
    }
    if evap_mm_day is not None:
        result["evap"] = np.full(shape, evap_mm_day / (DAY * 1000.0))
    return result


def test_less_than_one_bin_is_not_ready_and_reports_seconds():
    diagnostics = ClimateDiagnostics(bin_s=100.0, window_bins=12)
    latest = diagnostics.add_segment(
        start_step=0, count=5, dt_s=10.0, stats=_stats())
    report = diagnostics.report()

    assert latest["start_step"] == 0 and latest["end_step"] == 4
    assert latest["end_step_exclusive"] == 5
    assert report["coverage"]["covered_s"] == pytest.approx(50.0)
    assert report["coverage"]["complete_bins"] == 0
    assert report["coverage"]["window_coverage_fraction"] == pytest.approx(50/1200)
    assert not report["readiness"]["window_ready"]
    assert not report["readiness"]["ready"]
    assert not report["classification"]["available"]
    assert report["energy"]["drift_wm2_per_window"] is None
    assert "at least two" in report["energy"]["reason"]
    assert report["energy_converged"] is None
    assert report["climate_equilibrium"]["value"] is None


def test_full_window_is_ready_without_claiming_climate_equilibrium():
    segments = [_segment(i, data=_data()) for i in range(12)]
    report = ClimateDiagnostics(segments, bin_s=100.0, window_bins=12).report()

    assert report["readiness"]["window_ready"]
    assert report["readiness"]["data_ready"]
    assert report["readiness"]["classification_ready"]
    assert report["classification"]["available"]
    assert report["classification"]["scheme"] == "simplified_koppen_like"
    assert report["classification"]["full_koppen"] is False
    assert "not full Koppen" in report["classification"]["reference_note"]
    assert np.asarray(report["classification"]["grid_labels"]).shape == (32, 64)
    assert report["classification"]["dominant_label"] == "A_like"
    assert report["classification"]["dominant_area_fraction"] == pytest.approx(1.0)
    assert report["energy_converged"] is True
    # Native m/s water fluxes become mm/day, including the m -> mm factor.
    assert report["water"]["segments"][0]["net_mm_day"] == pytest.approx(4.0)
    assert report["water"]["segments"][0]["integral_mm"] == pytest.approx(400.0/DAY)
    assert report["energy"]["equilibrium_implied"] is False
    assert report["classification"]["equilibrium_implied"] is False
    assert report["climate_equilibrium"]["available"] is False
    assert report["climate_equilibrium"]["value"] is None
    json.dumps(report, allow_nan=False)


def test_dominant_label_uses_gaussian_cell_area_weights():
    segments = []
    for i in range(12):
        data = _data(temperature=250.0)
        data["ts"][0, 0, 0] = 300.0  # one tropical cell, not one tropical band
        segments.append(_segment(i, data=data))
    report = ClimateDiagnostics(segments, bin_s=100.0, window_bins=12).report()
    classification = report["classification"]

    assert classification["grid_labels"][0][0] == "A_like"
    assert classification["dominant_label"] == "E_like"
    assert 0.99 < classification["dominant_area_fraction"] < 1.0
    assert sum(classification["label_areas"].values()) == pytest.approx(1.0)


def test_scalar_stats_support_diagnostics_but_not_forced_grid_classification():
    report = diagnose_segments([_segment(i) for i in range(12)],
                               bin_s=100.0, window_bins=12)
    assert report["readiness"]["window_ready"]
    assert report["readiness"]["data_ready"]
    assert not report["readiness"]["classification_ready"]
    assert not report["classification"]["available"]
    assert report["classification"]["grid_labels"] is None
    assert "scalar" in report["classification"]["reason"]


def test_toa_linear_drift_per_window_and_total_with_finite_sample_requirement():
    one = ClimateDiagnostics([_segment(0, stats=_stats(ntr=4.0))],
                             bin_s=100.0, window_bins=12).report()
    assert one["energy"]["sample_count"] == 1
    assert one["energy"]["drift_wm2_per_window"] is None
    assert one["energy"]["total_drift_wm2"] is None
    assert "at least two" in one["energy"]["total_reason"]

    segments = [_segment(i, stats=_stats(ntr=float(i))) for i in range(12)]
    report = ClimateDiagnostics(segments, bin_s=100.0, window_bins=12).report()
    # One W/m2 per 100-second bin is 12 W/m2 per 1200-second window.
    assert report["energy"]["slope_wm2_per_s"] == pytest.approx(0.01)
    assert report["energy"]["drift_wm2_per_window"] == pytest.approx(12.0)
    assert report["energy"]["total_drift_wm2"] == pytest.approx(11.0)
    assert report["energy"]["total_fitted_span_s"] == pytest.approx(1100.0)
    assert report["energy_converged"] is False
    assert report["climate_equilibrium"]["value"] is None


def test_water_budget_mean_and_each_segment_and_window_integral():
    segments = []
    for i in range(12):
        segments.append(_segment(
            i * 30, count=30, dt=DAY,
            stats=_stats(pr=4.0, evap=1.5)))
    report = ClimateDiagnostics(segments).report()

    assert report["water"]["status"] == "available"
    assert report["water"]["mean_mm_day"] == pytest.approx(2.5)
    assert report["water"]["segment_integrals_mm"] == pytest.approx([75.0] * 12)
    assert report["water"]["window_integral_mm"] == pytest.approx(900.0)
    assert report["water"]["covered_integral_mm"] == pytest.approx(900.0)
    assert report["water"]["precipitation_window_integral_mm"] == pytest.approx(1440.0)


def test_missing_evap_is_explicitly_unavailable_and_never_zero_filled():
    segments = [_segment(i, data=_data(evap_mm_day=None if i == 3 else 1.0))
                for i in range(12)]
    report = ClimateDiagnostics(segments, bin_s=100.0, window_bins=12).report()

    assert report["water"]["status"] == "unavailable"
    assert report["water"]["mean_mm_day"] is None
    assert report["water"]["window_integral_mm"] is None
    assert report["water"]["covered_integral_mm"] is None
    assert report["water"]["segment_integrals_mm"][3] is None
    assert report["water"]["segments"][3]["evaporation_mm_day"] is None
    assert "evap" in report["water"]["reason"]
    assert "never filled with zero" in report["water"]["reason"]
    assert report["water"]["precipitation_window_integral_mm"] is not None
    # Net water availability is not silently converted into a classification.
    assert report["classification"]["available"]


def test_nan_and_inf_are_rejected_before_statistics():
    bad_stats = _stats()
    bad_stats["net_top_radiation_wm2"]["mean"] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        ClimateDiagnostics([_segment(0, stats=bad_stats)], bin_s=100.0)

    bad_data = _data()
    bad_data["pr"][0, 0, 0] = np.inf
    with pytest.raises(ValueError, match="non-finite"):
        ClimateDiagnostics([_segment(0, data=bad_data)], bin_s=100.0)


def test_rolling_window_uses_latest_complete_bins_not_partial_tail():
    segments = []
    step = 0
    for i in range(13):
        # The old extreme bin must fall out of the 12-bin rolling window.
        data = _data(temperature=200.0 if i == 0 else 300.0,
                     ntr=1000.0 if i == 0 else 0.0)
        segments.append(_segment(step, count=10, dt=10.0, data=data))
        step += 10
    segments.append(_segment(step, count=5, dt=10.0, data=_data()))
    report = ClimateDiagnostics(segments, bin_s=100.0, window_bins=12).report()

    assert report["coverage"]["complete_bins"] == 13
    assert report["coverage"]["covered_s"] == pytest.approx(1350.0)
    assert len(report["bins"]) == 14
    assert not report["bins"][-1]["complete"]
    assert report["energy"]["sample_bins"] == list(range(1, 13))
    assert report["energy"]["drift_wm2_per_window"] == pytest.approx(0.0)
    assert report["classification"]["window_temperature_area_mean_k"] == \
        pytest.approx(300.0)
    assert report["classification"]["dominant_label"] == "A_like"


def test_default_statistics_clock_is_seconds_not_a_physical_year():
    segments = [_segment(i * 30, count=30, dt=DAY,
                         stats=_stats(ntr=2.0)) for i in range(12)]
    report = ClimateDiagnostics(segments).report()

    assert report["coverage"]["statistics_bin_s"] == pytest.approx(30 * DAY)
    assert report["coverage"]["rolling_window_s"] == pytest.approx(360 * DAY)
    assert report["coverage"]["covered_s"] == pytest.approx(360 * DAY)
    assert report["coverage"]["complete_bins"] == 12
    assert report["coverage"]["time_unit"] == "seconds"
    assert report["coverage"]["bins_are_physical_years"] is False
    assert report["coverage"]["latest_segment"]["start_s"] == pytest.approx(330 * DAY)
    assert report["coverage"]["latest_segment"]["end_s"] == pytest.approx(360 * DAY)
    assert report["energy"]["drift_wm2_per_window"] == pytest.approx(0.0)
