"""N-body forcing and stable climate configuration (engine independent)."""
import numpy as np
import pytest

from o2xygen.atmosphere import default_atmosphere
from o2xygen.climate import (climate_grid, default_climate, climate_fingerprint,
                             forcing_at, gas_constant, surface_gravity, _surface_normals)
from o2xygen.constants import AU, DAY, G, L_SUN, M_EARTH, M_SUN, R_EARTH_MEAN
from o2xygen.climate_io import snapshot_summary
from o2xygen.system import System, Body, STAR, BODY


def _world(axis=(0., 0., 1.), phase=0.0):
    s = System("climate-test")
    s.add(Body("S1", STAR, mass_kg=M_SUN, pos0=np.array([AU, 0., 0.]),
               luminosity_w=L_SUN))
    s.add(Body("S2", STAR, mass_kg=M_SUN, pos0=np.array([0., AU, 0.]),
               luminosity_w=L_SUN))
    s.add(Body("P", BODY, mass_kg=M_EARTH, radius_m=R_EARTH_MEAN,
               pos0=np.zeros(3), spin_axis=np.array(axis),
               spin_phase_rad=phase))
    b = s.bodies["P"]
    b.extra["atmosphere"] = default_atmosphere()
    b.extra["climate"] = {"enabled": True, "resolution": "T21", "layers": 10}
    snap = {"t_days": 2.5,
            "bodies": {n: {"p": b.pos0.copy()} for n, b in s.bodies.items()},
            "spins": {"P": {"axis": np.array(axis), "phase_rad": phase}},
            "stars": {"S1": {"teff_k": 6000.0}, "S2": {"teff_k": 4000.0}},
            "luminosity_w": {"S1": L_SUN, "S2": L_SUN}}
    return s, snap


def test_grid_is_native_north_to_south_gaussian_order():
    grid = climate_grid("T21")
    assert grid["nlat"] == 32 and grid["nlon"] == 64
    assert grid["lat_deg"][0] > 80 and grid["lat_deg"][-1] < -80
    assert np.sum(grid["gaussian_weights"]) == pytest.approx(2.0)
    assert grid["lon_deg"][1] == pytest.approx(360.0 / 64)


def test_multiple_stars_keep_direction_and_flux_separate():
    s, snap = _world()
    f = forcing_at(s, snap, "P")
    assert len(f["stars"]) == 2
    assert f["t_s"] == pytest.approx(2.5 * DAY)
    assert f["total_flux_wm2"] == pytest.approx(2 * L_SUN / (4*np.pi*AU**2))
    for i, star in enumerate(f["stars"]):
        assert star["flux_wm2"] == pytest.approx(L_SUN/(4*np.pi*AU**2))
        assert star["mu"].shape == (32*64,)
        assert np.min(star["mu"]) >= 0.0 and np.max(star["mu"]) <= 1.0
    grid = climate_grid("T21")
    eq = int(np.argmin(np.abs(grid["lat_deg"])))
    expected = np.cos(np.radians(grid["lat_deg"][eq]))
    assert f["stars"][0]["mu"][eq*64] == pytest.approx(expected)
    assert f["stars"][1]["mu"][eq*64] == 0.0
    assert f["stars"][1]["mu"][eq*64+16] == pytest.approx(expected)


def test_spin_phase_changes_grid_without_changing_configuration_hash():
    s, snap = _world()
    cfg = default_climate(s.bodies["P"])
    before = climate_fingerprint(s.bodies["P"], cfg)
    f0 = forcing_at(s, snap, "P")
    s.bodies["P"].pos0 += 3 * AU
    s.bodies["P"].vel0 += 100
    s.bodies["P"].spin_phase_rad += np.pi / 2
    after = climate_fingerprint(s.bodies["P"], cfg)
    assert before == after
    snap["spins"]["P"]["phase_rad"] = np.pi / 2
    f1 = forcing_at(s, snap, "P")
    assert f1["stars"][0]["mu"][0] != f0["stars"][0]["mu"][0]


def test_tilted_normals_match_geographic_latitude():
    axis = np.array([0.2, -0.3, np.sqrt(1-.2**2-.3**2)])
    up = _surface_normals(axis, 0.73, np.array([-45., 0., 45.]), np.zeros(3))
    np.testing.assert_allclose(up @ axis,
        np.repeat(np.sin(np.radians([-45., 0., 45.])), 3), atol=1e-14)
    np.testing.assert_allclose(np.linalg.norm(up, axis=1), 1.0, atol=1e-14)


def test_opt_in_config_units_and_invalid_cloud_deck():
    s, _ = _world()
    b = s.bodies["P"]
    cfg = default_climate(b)
    assert cfg.pressure_pa == pytest.approx(101325.0)
    assert gas_constant(cfg) == pytest.approx(8314.46261815324 / 28.97)
    assert surface_gravity(b) == pytest.approx(G * M_EARTH / R_EARTH_MEAN**2)
    assert cfg.composition == tuple(sorted(b.extra["atmosphere"]["composition"].items()))
    with pytest.raises(ValueError):
        default_climate(Body("star", STAR, mass_kg=M_SUN,
                             extra={"climate": {"enabled": True},
                                    "atmosphere": default_atmosphere()}))
    b.extra["atmosphere"]["surface_model"] = "cloud_deck"
    with pytest.raises(ValueError, match="solid/ocean"):
        default_climate(b)


def test_snapshot_summary_native_shapes_and_precipitation_units():
    grid = climate_grid("T21")
    shape = (grid["nlat"], grid["nlon"])
    data = {
        "lat": grid["lat_deg"], "lon": grid["lon_deg"],
        "ts": np.full((1, *shape), 288.0),
        "ua": np.zeros((1, 10, *shape)),
        "va": np.zeros((1, 10, *shape)),
        "ntr": np.full((1, *shape), 2.5),
        "pr": np.full((1, *shape), 1.0e-8),
        "evap": np.full((1, *shape), 4.0e-9),
    }
    data["ua"][0, -1] = 3.0
    data["va"][0, -1] = 4.0
    stats = snapshot_summary(data, grid)
    assert stats["surface_temperature_k"]["mean"] == pytest.approx(288.0)
    assert stats["near_surface_wind_m_s"]["mean"] == pytest.approx(5.0)
    assert stats["net_top_radiation_wm2"]["mean"] == pytest.approx(2.5)
    assert stats["precipitation_mm_day"]["mean"] == pytest.approx(0.864)
    assert stats["evaporation_mm_day"]["mean"] == pytest.approx(0.3456)
