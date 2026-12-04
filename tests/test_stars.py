"""P2 star module: validate MIST interpolation against his displayed star.

Screenshot vector (参数估算结果 modal):
  当前质量 1.2899 M☉, 初始质量 1.29 M☉, 累计损失 0.00013 M☉ (0.01%),
  当前损失率 1.146e-13 M☉/yr,
  模型球形半径 926,278.85 km, 光度 2.8055 L☉, 有效温度 6,474.11 K.
The star's AGE is not visible -> recover it from (L, Teff), then check that
radius and current mass fall out consistently. That triangulates his whole
star pipeline (grid choice, interpolation, evolution application).
"""
from pathlib import Path
import numpy as np
import pytest

# grids ship with the repo: .data/MIST-compact volumes, extracted on first
# boot to .data/MIST (see server/mist_data.py); skip if never extracted
MIST_DIR = Path(__file__).resolve().parents[1] / ".data" / "MIST"
HAVE_DATA = (MIST_DIR / "feh_p0.00").is_dir()

pytestmark = pytest.mark.skipif(not HAVE_DATA, reason="MIST grids not downloaded yet")


@pytest.fixture(scope="module")
def grid():
    from o2xygen.stars import MistGrid
    dirs = {0.0: MIST_DIR / "feh_p0.00"}
    p25 = MIST_DIR / "feh_p0.25"
    if p25.is_dir():
        dirs[0.25] = p25
    return MistGrid(dirs)


def test_solve_age_then_check_radius_and_mass(grid):
    """BRACKET CLOSED with the p0.25 grid: his modal lists nodes
    "1.28/1.3 M☉ x [Fe/H] 0/0.25", and indeed the solution sits INSIDE the
    metallicity bracket: at [Fe/H] ~ 0.10, M = 1.29 M☉, age ~ 1.26 Gyr his
    whole triplet (L, Teff, R) is reproduced (log-residual ~ 6e-4)."""
    from o2xygen.constants import L_SUN, R_SUN
    import numpy as np

    tgt = np.array([np.log10(2.8055), np.log10(6474.11),
                    np.log10(926278.85 * 1000 / R_SUN)])
    results = {}
    for feh in (0.0, 0.05, 0.10, 0.15, 0.20, 0.25):
        age = grid.solve_age(1.29, feh, luminosity_lsun=2.8055, teff_k=6474.11)
        p = grid.evaluate(1.29, feh, age)
        got = np.array([np.log10(p.luminosity_w / L_SUN), np.log10(p.teff_k),
                        np.log10(p.radius_m / R_SUN)])
        results[feh] = (float(np.sqrt(np.sum((got - tgt) ** 2))), p, age)

    best_feh = min(results, key=lambda f: results[f][0])
    assert best_feh in (0.05, 0.10, 0.15)      # interior of the bracket
    resid, p, age = results[best_feh]
    assert resid < 2e-3
    assert p.radius_m / 1000.0 == pytest.approx(926278.85, rel=0.01)
    assert p.luminosity_w / L_SUN == pytest.approx(2.8055, rel=5e-3)
    assert p.teff_k == pytest.approx(6474.11, rel=5e-3)
    # current mass after wind: his 演化后当前质量 1.28987
    assert p.mass_msun == pytest.approx(1.28987, abs=1e-3)


def test_mass_loss_scale(grid):
    """His 当前损失率 1.146e-13 M☉/yr, from |star_mdot| at the solution.
    MESA reports dM/dt (negative on the MS); raw track at the bracket gives
    ~9.5e-14, same order."""
    p = grid.evaluate(1.29, 0.10, 1.256e9)
    assert p.mdot_msun_per_yr == pytest.approx(1.146e-13, rel=0.35)
    assert p.mdot_msun_per_yr > 0


def test_solar_age_sun(grid):
    """Sanity: 1.0 M☉, [Fe/H]=0 at 4.56 Gyr should look like the Sun."""
    p = grid.evaluate(1.0, 0.0, 4.56e9)
    assert p.teff_k == pytest.approx(5772.0, rel=0.03)
    assert p.radius_m == pytest.approx(6.957e8, rel=0.05)


def test_evaluate_clamps_off_grid_inputs_to_nearest_grid_point(grid):
    """User policy (2026-11-19): off-grid stars are approximated at the
    nearest covered grid point, never persisted as separate static props."""
    hi = grid._mini_ranges[0.0][1]
    lo = grid._mini_ranges[0.0][0]
    assert grid.evaluate(1.0e6, 0.0, 4.0e9) == grid.evaluate(hi, 0.0, 4.0e9)
    assert grid.evaluate(0.01, 0.0, 4.0e9) == grid.evaluate(lo, 0.0, 4.0e9)
    assert grid.evaluate(1.0, 0.0, -5.0) == grid.evaluate(1.0, 0.0, 1.0e6)
    assert grid.evaluate(1.0, 0.0, 1.0e12) == grid.evaluate(1.0, 0.0, 1.4e10)
    assert grid.evaluate(1.0, -5.0, 4.56e9) == grid.evaluate(1.0, 0.0, 4.56e9)
    assert grid.evaluate(1.0, 99.0, 4.56e9) == grid.evaluate(1.0, 0.25, 4.56e9)


def test_eep_phase_and_segments(grid):
    """MIST EEPs drive broad lifecycle stages and cached display segments."""
    assert grid.phase_at(1.0, 0.0, 1.0e6)["key"] == "pms"
    assert grid.phase_at(1.0, 0.0, 3.0e9)["key"] == "ms"
    assert grid.phase_at(1.0, 0.0, 1.4e10)["key"] in {"wd", "post_agb", "agb"}
    seg = grid.phase_segments(1.0, 0.0)
    assert len(seg) >= 3
    assert all(s["end_logage"] >= s["start_logage"] for s in seg)
    assert grid.phase_segments(1.0, 0.0) is seg   # cached, not recomputed


def test_expired_track_does_not_create_stellar_mass_gain(grid):
    """Regression: the 1.28 track endpoint must not vanish from the bracket."""
    before = grid.evaluate(1.29, 0.0, 4643554171.244147)
    after = grid.evaluate(1.29, 0.0, 4644440308.103679)
    # The old survivor-only interpolation jumped to 1.2787646 Msun here.
    assert before.mass_msun == pytest.approx(0.8430347349, rel=1e-9)
    assert after.mass_msun == pytest.approx(0.8430331197, rel=1e-9)
    assert after.mass_msun <= before.mass_msun


@pytest.mark.parametrize("nominal_mass", [50.0, 125.0])
def test_massive_track_uses_metadata_mini_and_current_star_mass(grid, nominal_mass):
    """Mini comes from metadata even after substantial early massive-star wind."""
    from o2xygen.constants import L_SUN
    from o2xygen.stars import load_track

    path = MIST_DIR / "feh_p0.00" / f"{int(nominal_mass * 100):05d}M.track.eep"
    tr = load_track(path)
    assert np.all(tr["mini"] == nominal_mass)
    assert np.all(tr["mass"] <= nominal_mass)

    # evaluate() clamps to 1 Myr.  At an exact initial-mass node, every output
    # must match that same track interpolated in log age, not a neighbouring
    # track selected by its already-depleted first-retained current mass.
    order = np.argsort(tr["age_yr"])
    logage = np.log10(1.0e6)
    logages = np.log10(tr["age_yr"][order])
    want_mass = 10.0 ** np.interp(logage, logages,
                                  np.log10(tr["mass"][order]))
    want_logl = np.interp(logage, logages, tr["logL"][order])
    got = grid.evaluate(nominal_mass, 0.0, 1.0e6)
    assert got.mass_msun == pytest.approx(want_mass, rel=1e-12)
    assert np.log10(got.luminosity_w / L_SUN) == pytest.approx(
        want_logl, abs=1e-12)
