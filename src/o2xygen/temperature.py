"""Equilibrium temperature models + screenshot calibration.

His footnote: temperature is derived from the summed stellar flux and varies
with orbital position ("随轨道变化"), excluding self-radiation, occultation
and atmospheric attenuation. The T-P/greenhouse refinement lives in the
atmosphere/Clima modules; this is the bare flux->T layer used for the
温度曲线/温度表.
"""
import numpy as np

from .constants import SIGMA

# Temperature regimes T^4 = (1 - A) * S / (k * sigma)
FAST_ROTATOR = 4.0    # planet-averaged:  S/4      (most common convention)
DAYSIDE = 2.0         # dayside average of cos(theta):  S/2
SUBSTELLAR = 1.0      # substellar point: S

_REGIMES = {"fast_rotator": FAST_ROTATOR, "dayside": DAYSIDE, "substellar": SUBSTELLAR}


def _parameters(albedo, greenhouse, regime):
    try:
        albedo = float(albedo)
        greenhouse = float(greenhouse)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("albedo and greenhouse must be finite numbers") from exc
    if not np.isfinite(albedo) or not 0.0 <= albedo <= 1.0:
        raise ValueError("albedo must be within 0..1")
    if not np.isfinite(greenhouse) or greenhouse < 0.0:
        raise ValueError("greenhouse must be finite and nonnegative")
    if regime not in _REGIMES:
        raise ValueError(f"unknown temperature regime {regime!r}")
    return albedo, greenhouse, _REGIMES[regime]


def equilibrium_temperature(flux_wm2: float, albedo: float = 0.09,
                            regime: str = "dayside",
                            greenhouse: float = 0.0) -> float:
    """T_eq such that T^4 = (1 - A)(1 + greenhouse) * S / (k sigma).

    greenhouse > 0 models a gray-atmosphere correction multiplicatively on T^4.

    Defaults follow ADR-0009: dayside-average regime, albedo 0.09 (his
    screenshot calibration: 861.46 W/m^2 <-> 288.238 K). Pass the parameters
    explicitly when a different convention is wanted.
    """
    albedo, greenhouse, k = _parameters(albedo, greenhouse, regime)
    try:
        flux = float(flux_wm2)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("flux_wm2 must be finite and nonnegative") from exc
    if not np.isfinite(flux) or flux < 0.0:
        raise ValueError("flux_wm2 must be finite and nonnegative")
    result = ((1.0 - albedo) * (1.0 + greenhouse) * flux / (k * SIGMA)) ** 0.25
    if not np.isfinite(result):
        raise ValueError("temperature inputs exceed the finite numeric range")
    return float(result)


def infer_flux_to_t4_factor(flux_wm2: float, temperature_k: float) -> float:
    """Effective (1-A)(1+gh) given S and T in fast-rotator units.

    Recon-by-numbers on the screenshot: S = 861.460022 W/m^2 <-> T = 288.238 K
    gives a factor of ~1.82, which a bare fast-rotator with albedo cannot
    produce ((1-A) <= 1). Consistent readings:
      * dayside regime with albedo ~0.09  (1.82/2)
      * fast rotator + gray greenhouse gh ~0.82
      * a moon-specific correction we have not yet identified
    Until more data appears, treat the factor as a free per-body parameter.
    """
    t4 = temperature_k**4
    return t4 * FAST_ROTATOR * SIGMA / flux_wm2


def temperature_series(flux_series, albedo: float = 0.09, regime: str = "dayside",
                       greenhouse: float = 0.0):
    """Vectorized version for the 温度曲线 (temperature vs days-from-epoch).

    Defaults follow ADR-0009 (same as equilibrium_temperature).
    """
    albedo, greenhouse, k = _parameters(albedo, greenhouse, regime)
    f = np.asarray(flux_series, dtype=float)
    if not np.all(np.isfinite(f)) or np.any(f < 0.0):
        raise ValueError("flux_series must contain finite, nonnegative values")
    result = ((1.0 - albedo) * (1.0 + greenhouse) * f / (k * SIGMA)) ** 0.25
    if not np.all(np.isfinite(result)):
        raise ValueError("temperature inputs exceed the finite numeric range")
    return result
