"""Independent semi-analytic Heston European-call reference."""

import cmath
import math

from scipy.integrate import quad  # type: ignore[import-untyped]

from robust_hedging.models.heston import HestonParameters
from robust_hedging.pricing.black_scholes import black_scholes_call_price


def heston_characteristic_function(argument: complex, parameters: HestonParameters) -> complex:
    """Return the Heston characteristic function of log terminal spot."""
    if parameters.xi == 0.0:
        integrated_variance = (
            parameters.theta * parameters.maturity
            + (parameters.v0 - parameters.theta)
            * (1.0 - math.exp(-parameters.kappa * parameters.maturity))
            / parameters.kappa
        )
        mean = (
            math.log(parameters.s0)
            + (parameters.r - parameters.q) * parameters.maturity
            - 0.5 * integrated_variance
        )
        return cmath.exp(1j * argument * mean - 0.5 * argument**2 * integrated_variance)

    iu = 1j * argument
    b = parameters.kappa - parameters.rho * parameters.xi * iu
    d = cmath.sqrt(b**2 + parameters.xi**2 * (argument**2 + iu))
    if d.real < 0.0:
        d = -d
    g = (b - d) / (b + d)
    decay = cmath.exp(-d * parameters.maturity)
    c = iu * (
        math.log(parameters.s0) + (parameters.r - parameters.q) * parameters.maturity
    ) + parameters.kappa * parameters.theta / parameters.xi**2 * (
        (b - d) * parameters.maturity - 2.0 * cmath.log((1.0 - g * decay) / (1.0 - g))
    )
    capital_d = (b - d) / parameters.xi**2 * (1.0 - decay) / (1.0 - g * decay)
    return cmath.exp(c + capital_d * parameters.v0)


def heston_call_price(
    parameters: HestonParameters,
    *,
    strike: float,
    integration_limit: float = 250.0,
    absolute_tolerance: float = 1e-9,
) -> float:
    """Price a European call using Heston probabilities P1 and P2.

    The implementation uses the stable characteristic-function branch and numerical
    quadrature. It is independent of both path simulators.
    """
    if not math.isfinite(strike) or strike <= 0.0:
        raise ValueError("strike must be finite and strictly positive")
    if not math.isfinite(integration_limit) or integration_limit <= 0.0:
        raise ValueError("integration_limit must be finite and strictly positive")
    if not math.isfinite(absolute_tolerance) or absolute_tolerance <= 0.0:
        raise ValueError("absolute_tolerance must be finite and strictly positive")
    if parameters.xi == 0.0:
        integrated_variance = (
            parameters.theta * parameters.maturity
            + (parameters.v0 - parameters.theta)
            * (1.0 - math.exp(-parameters.kappa * parameters.maturity))
            / parameters.kappa
        )
        return black_scholes_call_price(
            s0=parameters.s0,
            strike=strike,
            maturity=parameters.maturity,
            r=parameters.r,
            q=parameters.q,
            sigma=math.sqrt(max(integrated_variance / parameters.maturity, 0.0)),
        )

    log_strike = math.log(strike)
    forward_spot = parameters.s0 * math.exp((parameters.r - parameters.q) * parameters.maturity)

    def integrand(u: float, probability: int) -> float:
        active_u = max(u, 1e-12)
        characteristic = heston_characteristic_function(complex(active_u), parameters)
        if probability == 1:
            characteristic = heston_characteristic_function(complex(active_u, -1.0), parameters) / (
                forward_spot
            )
        value = cmath.exp(-1j * active_u * log_strike) * characteristic / (1j * active_u)
        return value.real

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
    probability_one = 0.5 + float(integral_one) / math.pi
    probability_two = 0.5 + float(integral_two) / math.pi
    price = (
        parameters.s0 * math.exp(-parameters.q * parameters.maturity) * probability_one
        - strike * math.exp(-parameters.r * parameters.maturity) * probability_two
    )
    return max(price, 0.0)
