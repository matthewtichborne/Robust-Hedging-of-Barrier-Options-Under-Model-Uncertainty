"""Independent killed-transition-density oracle for continuous barriers."""

import math

from scipy.integrate import quad  # type: ignore[import-untyped]


def up_and_out_call_price_quadrature(
    *,
    s0: float,
    strike: float,
    barrier: float,
    maturity: float,
    r: float,
    q: float,
    sigma: float,
) -> float:
    """Integrate payoff against the absorbing log-GBM transition density."""
    values = (s0, strike, barrier, maturity, r, q, sigma)
    if not all(math.isfinite(value) for value in values):
        raise ValueError("quadrature inputs must be finite")
    if s0 <= 0.0 or strike <= 0.0 or barrier <= max(s0, strike):
        raise ValueError("require barrier > max(s0, strike) > 0")
    if maturity <= 0.0 or sigma <= 0.0:
        raise ValueError("maturity and sigma must be strictly positive")

    log_spot = math.log(s0)
    log_barrier = math.log(barrier)
    log_strike = math.log(strike)
    log_drift = r - q - 0.5 * sigma**2
    variance = sigma**2 * maturity
    standard_deviation = math.sqrt(variance)
    image_start = 2.0 * log_barrier - log_spot
    image_weight = math.exp(2.0 * log_drift * (log_barrier - log_spot) / sigma**2)
    density_scale = 1.0 / (standard_deviation * math.sqrt(2.0 * math.pi))

    def normal_density(log_terminal: float, start: float) -> float:
        z = (log_terminal - start - log_drift * maturity) / standard_deviation
        return density_scale * math.exp(-0.5 * z**2)

    def integrand(log_terminal: float) -> float:
        killed_density = normal_density(log_terminal, log_spot) - image_weight * normal_density(
            log_terminal, image_start
        )
        return (math.exp(log_terminal) - strike) * killed_density

    integral, _ = quad(integrand, log_strike, log_barrier, epsabs=1e-12, epsrel=1e-12)
    return math.exp(-r * maturity) * float(integral)
