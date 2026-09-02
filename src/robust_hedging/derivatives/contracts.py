"""Validated derivative contract specifications."""

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class UpAndOutCall:
    """Zero-rebate, discretely monitored up-and-out European call."""

    strike: float
    barrier: float
    maturity: float

    def __post_init__(self) -> None:
        if not all(math.isfinite(value) for value in (self.strike, self.barrier, self.maturity)):
            raise ValueError("contract parameters must be finite")
        if self.strike <= 0.0 or self.maturity <= 0.0:
            raise ValueError("strike and maturity must be strictly positive")
        if self.barrier <= self.strike:
            raise ValueError("the Phase 2 up-and-out call requires barrier > strike")
