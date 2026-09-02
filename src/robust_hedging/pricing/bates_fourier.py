"""Independent semi-analytic Bates European-call reference."""

import cmath
import math

from scipy.integrate import quad  # type: ignore[import-untyped]

from robust_hedging.models.bates import BatesParameters
from robust_hedging.pricing.heston_fourier import heston_characteristic_function


def bates_characteristic_function(argument: complex, parameters: BatesParameters) -> complex:
    """Return the characteristic function of Bates log terminal spot."""
    jump_exponent = (
        cmath.exp(
            1j * argument * parameters.mean_log_jump
            - 0.5 * parameters.jump_volatility**2 * argument**2
        )
        - 1.0
        - 1j * argument * parameters.relative_jump_compensator
    )
    return heston_characteristic_function(argument, parameters.heston) * cmath.exp(
        parameters.jump_intensity * parameters.heston.maturity * jump_exponent
    )


def bates_call_price(
    parameters: BatesParameters,
    *,
    strike: float,
    integration_limit: float = 250.0,
    absolute_tolerance: float = 1e-9,
) -> float:
    """Price a European call from the Bates characteristic function."""
    if not math.isfinite(strike) or strike <= 0.0:
        raise ValueError("strike must be finite and strictly positive")
    if integration_limit <= 0.0 or absolute_tolerance <= 0.0:
        raise ValueError("integration settings must be strictly positive")
    log_strike = math.log(strike)
    heston = parameters.heston
    forward_spot = heston.s0 * math.exp((heston.r - heston.q) * heston.maturity)

    def integrand(u: float, probability: int) -> float:
        active_u = max(u, 1e-12)
        characteristic = bates_characteristic_function(complex(active_u), parameters)
        if probability == 1:
            characteristic = (
                bates_characteristic_function(complex(active_u, -1.0), parameters) / forward_spot
            )
        return (cmath.exp(-1j * active_u * log_strike) * characteristic / (1j * active_u)).real

    integral_one, _ = quad(
        lambda u: integrand(u, 1),
        0.0,
        integration_limit,
        epsabs=absolute_tolerance,
        epsrel=absolute_tolerance,
        limit=500,
    )
    integral_two, _ = quad(
        lambda u: integrand(u, 2),
        0.0,
        integration_limit,
        epsabs=absolute_tolerance,
        epsrel=absolute_tolerance,
        limit=500,
    )
    p1 = 0.5 + float(integral_one) / math.pi
    p2 = 0.5 + float(integral_two) / math.pi
    return max(
        heston.s0 * math.exp(-heston.q * heston.maturity) * p1
        - strike * math.exp(-heston.r * heston.maturity) * p2,
        0.0,
    )
