"""Step 1: Poisson demand generator (warm-up).

This concept is for understanding mean, variance and distribution.
Real demand analysis is done on real data in data.py.
"""
import numpy as np


def poisson_demand(mean: float, days: int, seed: int | None = 42) -> np.ndarray:
    """Return `days` daily demand values drawn from Poisson(mean)."""
    if mean < 0:
        raise ValueError("mean must be non-negative")
    if days <= 0:
        raise ValueError("days must be positive")
    rng = np.random.default_rng(seed)
    return rng.poisson(lam=mean, size=days)


def summarize(demand: np.ndarray) -> dict:
    """Return mean, variance and dispersion (variance / mean).

    For Poisson, dispersion is close to 1. Real sales often have
    dispersion above 1 (overdispersion), which affects model choice.
    """
    mean = float(demand.mean())
    var = float(demand.var(ddof=1))
    return {
        "mean": mean,
        "variance": var,
        "dispersion": var / mean if mean > 0 else float("nan"),
    }


if __name__ == "__main__":
    demand = poisson_demand(mean=20, days=30)
    print("Demand:", demand)
    print(summarize(demand))