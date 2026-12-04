"""Kelly arithmetic — computed and DISPLAYED for education only.

The raw Kelly fraction is never used to size a simulated position directly;
the risk manager caps risk at an independent hard limit far below it.
"""
from __future__ import annotations

import math


def kelly_fraction(p: float, b: float) -> float:
    """Binary-outcome Kelly: (p*b - q) / b. Returns NaN for invalid inputs."""
    if b is None or p is None or not (0.0 <= p <= 1.0) or not b > 0 or math.isnan(b) or math.isnan(p):
        return float("nan")
    return (p * b - (1.0 - p)) / b


def half_kelly(p: float, b: float) -> float:
    k = kelly_fraction(p, b)
    return 0.5 * k if not math.isnan(k) else k


def wilson_interval(wins: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    ph = wins / n
    den = 1 + z * z / n
    centre = (ph + z * z / (2 * n)) / den
    half = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / den
    return (centre - half, centre + half)
