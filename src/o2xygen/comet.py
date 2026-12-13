"""Pure water-ice comet activity and mass-loss calculations.

The persistent configuration belongs in ``body.extra["comet"]``.  This module
neither defines a body kind nor mutates a body/configuration: callers own the
inventory update and the integration timestep.

The activity model is local (substellar), with absorbed irradiance balanced by
thermal radiation and latent heat carried by Hertz--Knudsen sublimation.
"""
from __future__ import annotations

import math

import numpy as np

from .constants import SIGMA


# Water-ice sublimation constants (SI).  The Clausius--Clapeyron vapor pressure
# is anchored at the triple point and uses a constant sublimation enthalpy.
_TRIPLE_TEMPERATURE_K = 273.15
_TRIPLE_PRESSURE_PA = 611.657
_LATENT_HEAT_SUBLIMATION_J_KG = 2.834e6
_SPECIFIC_GAS_CONSTANT_WATER = 461.5
_WATER_MOLECULE_MASS_KG = 2.99150754e-26
_BOLTZMANN = 1.380649e-23
_EMISSIVITY = 1.0

_LOG_TRIPLE_PRESSURE = math.log(_TRIPLE_PRESSURE_PA)
_CC_EXPONENT_COEFFICIENT = (
    _LATENT_HEAT_SUBLIMATION_J_KG / _SPECIFIC_GAS_CONSTANT_WATER
)
_LOG_WATER_MOLECULE_MASS = math.log(_WATER_MOLECULE_MASS_KG)
_LOG_TWO_PI_K = math.log(2.0 * math.pi * _BOLTZMANN)
_LOG_LATENT_HEAT = math.log(_LATENT_HEAT_SUBLIMATION_J_KG)
_LOG_EMISSIVITY_SIGMA = math.log(_EMISSIVITY * SIGMA)

_DEFAULTS = {
    "active_fraction": 0.1,
    "volatile_fraction": 0.5,
    "dust_to_gas": 1.0,
    "activity_scale": 1.0,
    # Zero means the legacy isotropic model.  The effective jet is a
    # momentum-equivalent gas+dust stream through the nucleus barycenter.
    "jet_anisotropy": 0.0,
    "jet_speed_m_s": 500.0,
}


def _finite_float(value, name: str) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not math.isfinite(out):
        raise ValueError(f"{name} must be a finite number")
    return out


def normalize_comet_config(data, mass_kg=None, reset_inventory: bool = False) -> dict:
    """Validate and return a canonical, independent comet configuration.

    ``volatile_fraction`` is an input used only when (re)initializing the dry
    inventory.  It is deliberately not back-computed from the current mass:
    doing so would make the saved composition drift after every mass-loss step.
    If no mass and no saved ``dry_mass_kg`` are available, the latter is left
    absent until inventory initialization is possible.
    """
    if data is None:
        data = {}
    if not isinstance(data, dict):
        raise ValueError("comet configuration must be an object")

    out = {}
    for key, default in _DEFAULTS.items():
        out[key] = _finite_float(data.get(key, default), f"comet.{key}")
    for key in ("active_fraction", "volatile_fraction", "jet_anisotropy"):
        if not 0.0 <= out[key] <= 1.0:
            raise ValueError(f"comet.{key} must be within 0..1")
    for key in ("dust_to_gas", "activity_scale"):
        if out[key] < 0.0:
            raise ValueError(f"comet.{key} must be nonnegative")
    if out["jet_speed_m_s"] <= 0.0:
        raise ValueError("comet.jet_speed_m_s must be positive")
    try:
        direction = np.asarray(data.get("jet_direction", [0.0, 0.0, 1.0]),
                               dtype=float).reshape(3)
    except (TypeError, ValueError) as exc:
        raise ValueError("comet.jet_direction must contain three finite numbers") from exc
    norm = float(np.linalg.norm(direction))
    if not np.all(np.isfinite(direction)) or norm <= 0.0:
        raise ValueError("comet.jet_direction must be finite and nonzero")
    out["jet_direction"] = (direction / norm).tolist()

    mass = None if mass_kg is None else _finite_float(mass_kg, "mass_kg")
    if mass is not None and mass < 0.0:
        raise ValueError("mass_kg must be nonnegative")

    has_saved_dry_mass = "dry_mass_kg" in data
    if has_saved_dry_mass:
        dry_mass = _finite_float(data["dry_mass_kg"], "comet.dry_mass_kg")
        if dry_mass < 0.0:
            raise ValueError("comet.dry_mass_kg must be nonnegative")

    if mass is not None and (reset_inventory or not has_saved_dry_mass):
        dry_mass = mass * (1.0 - out["volatile_fraction"])
        has_saved_dry_mass = True
    if has_saved_dry_mass:
        if mass is not None and dry_mass > mass:
            raise ValueError("comet.dry_mass_kg must not exceed mass_kg")
        out["dry_mass_kg"] = float(dry_mass)
    from .meteor import normalize_meteoroid_config
    out.update(normalize_meteoroid_config(data))
    return out


def _position_from_state(state, name: str) -> np.ndarray:
    """Accept either a position vector or the project's ``(position, velocity)``."""
    try:
        array = np.asarray(state, dtype=float)
        position = array if array.shape == (3,) else np.asarray(state[0], dtype=float)
        position = position.reshape(3)
    except (TypeError, ValueError, IndexError) as exc:
        raise ValueError(f"state position for {name!r} must contain three numbers") from exc
    if not np.all(np.isfinite(position)):
        raise ValueError(f"state position for {name!r} must be finite")
    return position


def irradiance_from_states(body_name: str, states: dict, stars,
                           luminosity_w: dict | None = None) -> dict[str, float]:
    """Return each star's irradiance at ``body_name`` and their sum, in W/m².

    ``states`` may contain project-style ``(position_m, velocity_m_s)`` pairs
    or bare position vectors.  A luminosity override is looked up by star name.
    """
    try:
        body_state = states[body_name]
    except KeyError as exc:
        raise ValueError(f"missing state for body {body_name!r}") from exc
    position = _position_from_state(body_state, body_name)
    out: dict[str, float] = {}

    for star in stars:
        name = star.name
        try:
            star_state = states[name]
        except KeyError as exc:
            raise ValueError(f"missing state for star {name!r}") from exc
        star_position = _position_from_state(star_state, name)
        distance = float(np.linalg.norm(position - star_position))
        if not math.isfinite(distance):
            raise ValueError(f"distance between {body_name!r} and {name!r} must be finite")
        if distance == 0.0:
            raise ValueError(
                f"irradiance of {body_name!r} undefined at zero distance from star {name!r}"
            )
        value = (luminosity_w or {}).get(name, star.luminosity_w)
        luminosity = _finite_float(value, f"luminosity_w[{name!r}]")
        if luminosity < 0.0:
            raise ValueError(f"luminosity_w[{name!r}] must be nonnegative")
        denominator = 4.0 * math.pi * distance * distance
        if denominator == 0.0:
            raise ValueError(f"distance between {body_name!r} and {name!r} is too small")
        irradiance = luminosity / denominator
        if not math.isfinite(irradiance):
            raise ValueError(f"irradiance from star {name!r} is not finite")
        out[name] = float(irradiance)

    total = math.fsum(out.values())
    if not math.isfinite(total):
        raise ValueError("total irradiance must be finite")
    out["total"] = float(total)
    return out


def _log_sublimation_flux(temperature_k: float) -> float:
    """log(Z), where Z is Hertz--Knudsen mass flux in kg/(m² s)."""
    if temperature_k <= 0.0:
        return -math.inf
    log_pressure = _LOG_TRIPLE_PRESSURE + _CC_EXPONENT_COEFFICIENT * (
        1.0 / _TRIPLE_TEMPERATURE_K - 1.0 / temperature_k
    )
    return log_pressure + 0.5 * (
        _LOG_WATER_MOLECULE_MASS - _LOG_TWO_PI_K - math.log(temperature_k)
    )


def _sublimation_flux(temperature_k: float) -> float:
    log_flux = _log_sublimation_flux(temperature_k)
    return math.exp(log_flux) if log_flux > -745.0 else 0.0


def _energy_residual(temperature_k: float, radiative_temperature_k: float,
                     log_absorbed_irradiance: float) -> float:
    """Energy residual divided by absorbed irradiance, evaluated safely."""
    if temperature_k <= 0.0:
        return -1.0
    radiative_fraction = (temperature_k / radiative_temperature_k) ** 4
    log_sublimation_fraction = (
        _LOG_LATENT_HEAT + _log_sublimation_flux(temperature_k)
        - log_absorbed_irradiance
    )
    # At >= 0 the latent term alone already balances/exceeds the input.  Avoid
    # evaluating exp() above its range; only the residual's sign is then needed.
    if log_sublimation_fraction >= 0.0:
        return 1.0
    sublimation_fraction = (
        math.exp(log_sublimation_fraction)
        if log_sublimation_fraction > -745.0 else 0.0
    )
    return radiative_fraction + sublimation_fraction - 1.0


def _equilibrium_temperature(irradiance_wm2: float, albedo: float) -> float:
    absorbed = (1.0 - albedo) * irradiance_wm2
    if absorbed == 0.0:
        return 0.0
    if not math.isfinite(absorbed):
        raise ValueError("absorbed irradiance must be finite")

    # The no-sublimation temperature is a rigorous upper bracket.  Computing
    # it in log space avoids overflow in T**4 for very large, finite fluxes.
    log_absorbed = math.log(absorbed)
    radiative_temperature = math.exp(
        0.25 * (log_absorbed - _LOG_EMISSIVITY_SIGMA)
    )
    low, high = 0.0, radiative_temperature
    for _ in range(90):
        middle = 0.5 * (low + high)
        if middle == low or middle == high:
            break
        if _energy_residual(middle, radiative_temperature, log_absorbed) <= 0.0:
            low = middle
        else:
            high = middle
    return 0.5 * (low + high)


def water_ice_activity(irradiance_wm2: float, radius_m: float, albedo: float,
                       config: dict | None, current_mass_kg: float) -> dict:
    """Solve local water-ice equilibrium and return instantaneous loss rates.

    Gas production is ``4*pi*R²*active_fraction*activity_scale*Z(T)`` and dust
    production is ``dust_to_gas`` times gas production.  The returned
    ``active`` flag denotes positive gas production; ``exhausted`` independently
    reports that current mass has reached the saved dry-mass floor.
    """
    irradiance = _finite_float(irradiance_wm2, "irradiance_wm2")
    radius = _finite_float(radius_m, "radius_m")
    albedo_value = _finite_float(albedo, "albedo")
    current_mass = _finite_float(current_mass_kg, "current_mass_kg")
    if irradiance < 0.0:
        raise ValueError("irradiance_wm2 must be nonnegative")
    if radius < 0.0:
        raise ValueError("radius_m must be nonnegative")
    if not 0.0 <= albedo_value <= 1.0:
        raise ValueError("albedo must be within 0..1")
    if current_mass < 0.0:
        raise ValueError("current_mass_kg must be nonnegative")

    cfg = normalize_comet_config(config, current_mass)
    # A missing inventory is initialized from the current mass by normalization.
    dry_mass = cfg["dry_mass_kg"]
    exhausted = current_mass <= dry_mass
    temperature = _equilibrium_temperature(irradiance, albedo_value)

    enabled = (
        irradiance > 0.0
        and albedo_value < 1.0
        and radius > 0.0
        and cfg["active_fraction"] > 0.0
        and cfg["activity_scale"] > 0.0
        and not exhausted
    )
    gas = 0.0
    if enabled:
        gas = (
            4.0 * math.pi * radius * radius
            * cfg["active_fraction"] * cfg["activity_scale"]
            * _sublimation_flux(temperature)
        )
    dust = cfg["dust_to_gas"] * gas
    mass_loss = gas + dust
    if not all(math.isfinite(value) and value >= 0.0
               for value in (temperature, gas, dust, mass_loss)):
        raise ValueError("comet activity produced a non-finite loss rate")
    return {
        "equilibrium_temperature_k": float(temperature),
        "gas_kg_s": float(gas),
        "dust_kg_s": float(dust),
        "mass_loss_kg_s": float(mass_loss),
        "active": bool(gas > 0.0),
        "exhausted": bool(exhausted),
    }


def apply_mass_loss(current_mass, dry_mass, rate, dt) -> float:
    """Apply nonnegative loss without crossing the dry floor or increasing mass."""
    mass = _finite_float(current_mass, "current_mass")
    floor = _finite_float(dry_mass, "dry_mass")
    loss_rate = _finite_float(rate, "rate")
    timestep = _finite_float(dt, "dt")
    if mass < 0.0 or floor < 0.0:
        raise ValueError("current_mass and dry_mass must be nonnegative")
    if floor > mass:
        raise ValueError("dry_mass must not exceed current_mass")
    if loss_rate < 0.0:
        raise ValueError("rate must be nonnegative")
    if timestep < 0.0:
        raise ValueError("dt must be nonnegative")

    requested_loss = loss_rate * timestep
    if not math.isfinite(requested_loss) or requested_loss >= mass - floor:
        return float(floor)
    return float(mass - requested_loss)


# ---------------------------------------------------------------------------
# Display-oriented tail state.  These are analytic escaping-grain/gas
# approximations, not extra gravitational particles and not an MHD model.
_TAIL_SPEED_OF_LIGHT = 299_792_458.0
_TAIL_GRAIN_RADIUS_M = 1.0e-6
_TAIL_GRAIN_DENSITY = 1000.0
_TAIL_SOLAR_WIND_SPEED = 400_000.0
_TAIL_REFERENCE_PRODUCTION = 100.0       # kg/s; soft visible-activity scale


def _velocity_from_state(state, name: str) -> np.ndarray:
    try:
        velocity = np.asarray(state[1], dtype=float).reshape(3)
    except (TypeError, ValueError, IndexError) as exc:
        raise ValueError(f"state velocity for {name!r} must contain three numbers") from exc
    if not np.all(np.isfinite(velocity)):
        raise ValueError(f"state velocity for {name!r} must be finite")
    return velocity


def _unit_or_zero(vector: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    return vector / norm if norm > 0.0 and math.isfinite(norm) else np.zeros(3)


def _visibility(production_kg_s: float) -> float:
    # Saturating column-brightness proxy: dormant tails vanish continuously,
    # while a very productive comet does not acquire an unbounded HDR gain.
    return float(-math.expm1(-max(0.0, production_kg_s)
                             / _TAIL_REFERENCE_PRODUCTION))


def body_vector_to_world(direction, spin: dict) -> np.ndarray:
    """Rotate a body-fixed vector into world axes using the observation frame.

    At phase zero, local X is world +X projected onto the equatorial plane
    (fallback +Y at the pole), local Y is axis×X and local Z is the spin axis.
    Rotation then follows the authoritative spin phase.  This is deliberately
    the same material convention as observation points, not a renderer-only
    quaternion or an independently advancing client clock.
    """
    try:
        axis = np.asarray(spin.get("axis"), dtype=float).reshape(3) \
            if spin.get("axis") is not None else np.asarray(spin["w"], dtype=float).reshape(3)
        phase = float(spin.get("phase_rad", spin.get("phase", 0.0)))
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("spin must provide axis/w and phase") from exc
    norm = float(np.linalg.norm(axis))
    if norm <= 0.0 or not np.all(np.isfinite(axis)) or not math.isfinite(phase):
        raise ValueError("spin axis must be finite and nonzero")
    axis = axis / norm
    reference = np.array([1.0, 0.0, 0.0]) - axis * axis[0]
    if np.linalg.norm(reference) < 1e-12:
        reference = np.array([0.0, 1.0, 0.0]) - axis * axis[1]
    reference /= np.linalg.norm(reference)
    meridian = (reference * math.cos(phase)
                + np.cross(axis, reference) * math.sin(phase)
                + axis * float(np.dot(axis, reference)) * (1.0 - math.cos(phase)))
    prime_vertical = np.cross(axis, meridian)
    local = np.asarray(direction, dtype=float).reshape(3)
    return local[0] * meridian + local[1] * prime_vertical + local[2] * axis


def effective_jet_state(body, activity: dict, spin: dict,
                        current_mass_kg: float) -> dict:
    """Effective directed ejection momentum and recoil acceleration.

    ``jet_anisotropy`` is the fraction of total mass-loss momentum assigned to
    one effective body-fixed stream; the remainder is isotropic.  The stream
    passes through the center of mass, so this first stage applies no torque.
    """
    cfg = normalize_comet_config(body.extra.get("comet"), current_mass_kg)
    direction_body = np.asarray(cfg["jet_direction"], dtype=float)
    spin = dict(spin)
    if spin.get("axis") is None and np.linalg.norm(spin.get("w", [0, 0, 0])) == 0.0:
        spin["axis"] = body.spin_axis
    direction_world = body_vector_to_world(direction_body, spin)
    momentum_rate = (cfg["jet_anisotropy"] * activity["mass_loss_kg_s"]
                     * cfg["jet_speed_m_s"] * direction_world)
    mass = _finite_float(current_mass_kg, "current_mass_kg")
    recoil = -momentum_rate / mass if mass > 0.0 else np.zeros(3)
    return {
        "anisotropy": cfg["jet_anisotropy"],
        "speed_m_s": cfg["jet_speed_m_s"],
        "direction_body": direction_body.tolist(),
        "direction_world": direction_world.tolist(),
        "relative_momentum_rate_kg_m_s2": momentum_rate.tolist(),
        "recoil_acceleration_m_s2": recoil.tolist(),
        "applies_torque": False,
    }


def jet_impulse(body, activity_start: dict, activity_end: dict,
                spin_start: dict, dt_s: float, actual_loss_kg=None) -> np.ndarray:
    """Integrate relative jet momentum over one activity interval.

    Production is linear between its endpoints.  Uniform spin is integrated
    analytically about mid-phase, INCLUDING the covariance of production slope
    and transverse direction.  Constant-production whole turns cancel, but a
    rising/falling stream need not.  If the dry inventory truncates mass loss,
    J is scaled by the same actual/trapezoidal fraction so jet speed cannot be
    amplified by a tiny remaining inventory.
    """
    dt = _finite_float(dt_s, "dt_s")
    if dt < 0.0:
        raise ValueError("dt_s must be nonnegative")
    cfg = normalize_comet_config(body.extra.get("comet"))
    q0 = float(activity_start["mass_loss_kg_s"])
    q1 = float(activity_end["mass_loss_kg_s"])
    mean_rate = 0.5 * (q0 + q1)
    if dt == 0.0 or mean_rate == 0.0 or cfg["jet_anisotropy"] == 0.0:
        return np.zeros(3)
    rate = float(spin_start.get("rate_rad_s", np.linalg.norm(
        spin_start.get("w", [0.0, 0.0, 0.0]))))
    phase = float(spin_start.get("phase_rad", spin_start.get("phase", 0.0)))
    if not math.isfinite(rate) or not math.isfinite(phase):
        raise ValueError("jet spin rate/phase must be finite")
    delta = rate * dt
    middle_spin = dict(spin_start)
    middle_spin["phase_rad"] = phase + 0.5 * delta
    middle_spin.pop("phase", None)
    direction = body_vector_to_world(cfg["jet_direction"], middle_spin)
    axis = np.asarray(middle_spin.get("axis"), dtype=float) \
        if middle_spin.get("axis") is not None else np.asarray(
            middle_spin.get("w"), dtype=float)
    axis = np.asarray(axis, dtype=float).reshape(3)
    axis /= np.linalg.norm(axis)
    parallel = axis * float(np.dot(axis, direction))
    transverse = direction - parallel
    prime = np.cross(axis, direction)
    x = 0.5 * delta
    average_factor = (1.0 - x*x/6.0 + x**4/120.0
                      if abs(x) < 1e-3 else math.sin(x) / x)
    # Integral of the centered linear slope against the rotating transverse
    # vector: K = 0.5*dt²*(sin(x)-x*cos(x))/x², multiplied by axis×direction.
    covariance_factor = (x/3.0 - x**3/30.0 + x**5/840.0
                         if abs(x) < 1e-3 else
                         0.5 * (math.sin(x) - x * math.cos(x)) / (x*x))
    slope = (q1 - q0) / dt
    impulse = cfg["jet_anisotropy"] * cfg["jet_speed_m_s"] * (
        mean_rate * dt * (parallel + average_factor * transverse)
        + slope * (dt*dt * covariance_factor) * prime)
    raw_mass = mean_rate * dt
    if actual_loss_kg is not None:
        actual = _finite_float(actual_loss_kg, "actual_loss_kg")
        if actual < 0.0:
            raise ValueError("actual_loss_kg must be nonnegative")
        if raw_mass > 0.0:
            impulse *= min(1.0, actual / raw_mass)
    if not np.all(np.isfinite(impulse)):
        raise ValueError("comet jet impulse must be finite")
    return impulse


def tail_activity_state(body, states: dict, stars, luminosity_w=None,
                        observer_position=None, current_mass_kg=None,
                        spin=None) -> dict:
    """Return activity plus physical coma/dust/ion-tail rendering inputs.

    All vectors are world-frame SI values.  Dust follows the summed radiation
    acceleration and carries a bounded orbital-lag curvature.  Ion flow uses
    the irradiance-weighted radial stellar wind with relative-velocity
    aberration.  This explicit multi-star approximation remains smooth; it
    does not invent one independent plasma tail per star.

    Brightness is a dimensionless display driver derived from production and,
    when an observer is supplied, a clamped dust forward-scattering phase.
    Lengths and widths remain physical metres and are projected by the client.
    """
    from .constants import AU, DAY

    name = body.name
    position = _position_from_state(states[name], name)
    velocity = _velocity_from_state(states[name], name)
    mass = _finite_float(body.mass_kg if current_mass_kg is None
                         else current_mass_kg, "body.mass_kg")
    # The live simulation's current mass may differ from the catalog epoch
    # input, so callers explicitly supply the particle mass at this epoch.
    irradiance = irradiance_from_states(name, states, stars, luminosity_w)
    activity = water_ice_activity(irradiance["total"], body.radius_m,
                                  body.albedo, body.extra.get("comet"), mass)
    if spin is None:
        spin = {"axis": body.spin_axis, "phase_rad": body.spin_phase_rad}
    jet = effective_jet_state(body, activity, spin, mass)
    zero = [0.0, 0.0, 0.0]
    result = {**activity, "irradiance_wm2": irradiance["total"],
              "model": "water_ice_hk_v1", "jet": jet,
              "coma": {"radius_m": 0.0, "brightness": 0.0},
              "dust_tail": {"direction": zero.copy(), "curve_m": zero.copy(),
                            "length_m": 0.0, "width_m": 0.0, "brightness": 0.0},
              "ion_tail": {"direction": zero.copy(), "curve_m": zero.copy(),
                           "length_m": 0.0, "width_m": 0.0, "brightness": 0.0}}
    if not activity["active"] or irradiance["total"] <= 0.0:
        return result

    acceleration = np.zeros(3)
    ion_flow = np.zeros(3)
    dominant = None
    for star in stars:
        star_position = _position_from_state(states[star.name], star.name)
        star_velocity = _velocity_from_state(states[star.name], star.name)
        delta = position - star_position
        distance = float(np.linalg.norm(delta))
        radial = delta / distance
        flux = irradiance[star.name]
        lum = (luminosity_w or {}).get(star.name, star.luminosity_w)
        # Optically thin spherical grain, Q_pr=1: radiation acceleration is
        # 3 L / (16 pi c rho a d²).  It sets both direction and dust travel.
        a = 3.0 * float(lum) / (16.0 * math.pi * _TAIL_SPEED_OF_LIGHT
                                * _TAIL_GRAIN_DENSITY * _TAIL_GRAIN_RADIUS_M
                                * distance * distance)
        acceleration += a * radial
        relative_velocity = velocity - star_velocity
        ion_flow += flux * (_TAIL_SOLAR_WIND_SPEED * radial - relative_velocity)
        if dominant is None or flux > dominant[0]:
            dominant = (flux, radial, relative_velocity)

    dust_direction = _unit_or_zero(acceleration)
    ion_direction = _unit_or_zero(ion_flow)
    dust_activity = _visibility(activity["dust_kg_s"])
    ion_activity = _visibility(activity["gas_kg_s"])
    dust_age = 20.0 * DAY * dust_activity**0.35
    ion_age = 2.0 * DAY * ion_activity**0.25
    dust_length = (50.0 * dust_age
                   + 0.5 * float(np.linalg.norm(acceleration)) * dust_age**2)
    ion_length = _TAIL_SOLAR_WIND_SPEED * ion_age
    dust_length = min(5.0 * AU, dust_length)
    ion_length = min(10.0 * AU, ion_length)
    dust_width = max(body.radius_m * 20.0, 0.12 * dust_length)
    ion_width = max(body.radius_m * 8.0, 0.018 * ion_length)

    curve = np.zeros(3)
    if dominant is not None and dust_length > 0.0:
        _, radial, relative_velocity = dominant
        transverse = relative_velocity - float(np.dot(relative_velocity, radial)) * radial
        curve = -0.5 * transverse * dust_age
        norm = float(np.linalg.norm(curve))
        if norm > 0.35 * dust_length:
            curve *= 0.35 * dust_length / norm

    phase_gain = 1.0
    if observer_position is not None:
        observer = np.asarray(observer_position, dtype=float).reshape(3)
        to_observer = _unit_or_zero(observer - position)
        if dominant is not None and np.any(to_observer):
            # Henyey--Greenstein g=0.6, relative to isotropic scattering.
            g = 0.6
            cosine = float(np.clip(np.dot(to_observer, dust_direction), -1.0, 1.0))
            phase_gain = (1.0 - g * g) / max(
                1e-12, (1.0 + g * g - 2.0 * g * cosine)**1.5)
            phase_gain = float(np.clip(phase_gain, 0.15, 4.0))
    result["coma"] = {
        "radius_m": float(min(1.0e9, max(body.radius_m * 50.0,
                                      2.0e8 * math.sqrt(ion_activity)))),
        "brightness": ion_activity * phase_gain,
    }
    result["dust_tail"] = {
        "direction": dust_direction.tolist(), "curve_m": curve.tolist(),
        "length_m": float(dust_length), "width_m": float(dust_width),
        "brightness": dust_activity * phase_gain,
    }
    result["ion_tail"] = {
        "direction": ion_direction.tolist(), "curve_m": zero.copy(),
        "length_m": float(ion_length), "width_m": float(ion_width),
        "brightness": ion_activity,
    }
    return result
