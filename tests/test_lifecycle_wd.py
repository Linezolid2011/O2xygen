"""WD lifecycle must never substitute a progenitor during grid loading."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from o2xygen.constants import M_EARTH, M_SUN, R_EARTH_MEAN
from o2xygen.lifecycle import resolve_stellar, evaluate_stellar
from o2xygen.system import System, Body, STAR, BODY


class FakeMist:
    def final_point(self, mini, feh):
        return {"age_yr": 76.9612105e6, "mass_msun": 1.2032585952}

    def evaluate(self, *args):
        raise AssertionError("a WD must not fall back to the progenitor endpoint")


class FakeWD:
    def __init__(self, covered):
        self.covered = covered

    def wd_mass_covered(self, mass, feh):
        return self.covered

    def is_wd_age(self, mini, feh, age):
        return True


def test_missing_wd_grids_are_unavailable_not_giant_progenitor():
    args = (6.0, 0.0, 77.0246214e6, FakeMist(), None, None)
    assert resolve_stellar(*args)["model"] == "unavailable"
    with pytest.raises(ValueError, match="not ready"):
        evaluate_stellar(*args)


def test_out_of_mist3_mass_uses_wdcool_even_when_wd_grid_missing():
    cool = SimpleNamespace(evaluate=lambda *args: "wdcool-result")
    assert evaluate_stellar(6.0, 0.0, 77.0246214e6,
                            FakeMist(), None, cool) == "wdcool-result"
    assert resolve_stellar(6.0, 0.0, 77.0246214e6,
                           FakeMist(), FakeWD(False), None)["model"] == "unavailable"


def test_covered_wd_uses_mist3_and_preformation_still_uses_mist():
    assert resolve_stellar(6.0, 0.0, 77.0246214e6,
                           FakeMist(), FakeWD(True), None)["model"] == "mist3_wd"
    assert resolve_stellar(6.0, 0.0, 70e6, FakeMist(), None, None)["model"] == "mist"


def test_body_json_masks_seed_outputs_until_properties_ready():
    from app import body_json
    b = Body("E", STAR, mass_kg=6*M_SUN, radius_m=1.7e9,
             luminosity_w=8.8e29, extra={"teff_k": 100000, "mini_msun": 6})
    d = body_json(b, properties_ready=False)
    assert d["properties_ready"] is False
    assert d["mass_kg"] is None and d["radius_m"] is None
    assert d["luminosity_w"] is None and "teff_k" not in d["extra"]
    assert d["extra"]["mini_msun"] == 6       # MIST input remains available
    assert b.mass_kg == 6*M_SUN               # no mutation of the input seed


def test_system_marks_only_unsettled_stars_pending(monkeypatch):
    import app
    world = System("pending")
    world.add(Body("E", STAR, mass_kg=6*M_SUN, radius_m=1.7e9,
                   extra={"mini_msun": 6.0, "feh": 0.0, "age0_gyr": .077}))
    world.add(Body("P", BODY, mass_kg=M_EARTH, radius_m=R_EARTH_MEAN))
    fake = SimpleNamespace(sim=SimpleNamespace(t_s=0.0, integrator="ias15", dt_s=1.0),
                           _star_props_at=lambda t: {})
    monkeypatch.setattr(app, "SYSTEM", world)
    monkeypatch.setattr(app, "WS", fake)
    got = app.api_get_system()
    star = next(b for b in got["bodies"] if b["kind"] == "star")
    planet = next(b for b in got["bodies"] if b["kind"] == "body")
    assert star["properties_ready"] is False and star["mass_kg"] is None
    assert planet["properties_ready"] is True and planet["mass_kg"] == M_EARTH
