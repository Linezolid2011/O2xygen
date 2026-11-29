"""White Rose's Πυρσός must be both dynamically inner and volatile-sustainable."""
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "server"))

from o2xygen.comet import water_ice_activity
from o2xygen.constants import AU, DAY, G, L_SUN
from o2xygen.kepler import Elements, elements_to_state
from o2xygen.nbody import rv_to_elements
from o2xygen.system import COMET
from preset import build_preset


def test_pyrsos_preset_has_stable_inner_elements_and_valid_inventory():
    system = build_preset()
    comet = system.bodies["Πυρσός"]
    star = system.bodies["Αστραία"]
    assert comet.kind == COMET
    assert comet.mass_kg == 2.0e12
    assert comet.extra.get("atmosphere") is None
    assert comet.extra["comet"]["dry_mass_kg"] == pytest.approx(7.6e11)
    assert comet.extra["comet"]["active_fraction"] == 0.01
    assert comet.extra["comet"]["activity_scale"] == 0.1
    assert all(point["body"] != comet.name for point in system.observation_points)
    elements = rv_to_elements(comet.pos0 - star.pos0, comet.vel0 - star.vel0,
                              G * (comet.mass_kg + star.mass_kg))
    assert elements.a_m == pytest.approx(1.25 * AU, rel=1e-12)
    assert elements.e == pytest.approx(0.20, abs=1e-12)
    assert elements.a_m * (1.0 - elements.e) == pytest.approx(AU, rel=1e-12)
    assert elements.a_m * (1.0 + elements.e) == pytest.approx(1.5 * AU, rel=1e-12)


def test_pyrsos_integrated_orbit_loss_is_sustainable_but_still_active():
    """Numerically integrate production, rather than judging by perihelion alone.

    The settled Αστραία luminosity is about 2.37 Lsun. At the old 3.4 AU/e=.58
    design this integral was ~16% of volatiles per orbit. The replacement must
    remain below 0.2%, with >20 kg/s perihelion gas for a visible analytic tail.
    """
    system = build_preset()
    comet = system.bodies["Πυρσός"]
    star = system.bodies["Αστραία"]
    config = comet.extra["comet"]
    a, e = 1.25 * AU, 0.20
    mu = G * (star.mass_kg + comet.mass_kg)
    period = 2.0 * math.pi * math.sqrt(a**3 / mu)
    times = np.linspace(0.0, period, 4096)
    orbit = Elements(a_m=a, e=e)
    rates, gas = [], []
    for t in times:
        position, _ = elements_to_state(orbit, mu, float(t))
        distance = float(np.linalg.norm(position))
        irradiance = 2.4 * L_SUN / (4.0 * math.pi * distance * distance)
        activity = water_ice_activity(irradiance, comet.radius_m, comet.albedo,
                                      config, comet.mass_kg)
        rates.append(activity["mass_loss_kg_s"])
        gas.append(activity["gas_kg_s"])
    loss = float(np.trapezoid(rates, times))
    volatile = comet.mass_kg - config["dry_mass_kg"]
    assert max(gas) > 20.0
    assert 0.0 < loss < 0.002 * volatile
    assert volatile / loss > 500.0
