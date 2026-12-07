"""Inference for a regression on country pairs, whose errors correlate when two pairs share a
country: the dyadic-robust t (Fafchamps and Gubert 2007) and a QAP permutation p (Krackhardt 1988)."""
from __future__ import annotations

import numpy as np
import pandas as pd


def _ols(y: np.ndarray, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    design = np.column_stack([np.ones_like(x), x])
    beta = np.linalg.solve(design.T @ design, design.T @ y)
    return design, beta, y - design @ beta


def dyadic_t(pairs: pd.DataFrame) -> float:
    """The slope of `rho` on `control` over its standard error, the errors of any two pairs that
    share a country (`a` or `b`) free to correlate, each pair with itself included."""
    design, beta, resid = _ols(pairs["rho"].to_numpy(float), pairs["control"].to_numpy(float))
    a, b = pairs["a"].to_numpy(), pairs["b"].to_numpy()
    share = ((a[:, None] == a) | (a[:, None] == b) | (b[:, None] == a) | (b[:, None] == b))
    score = design * resid[:, None]
    bread = np.linalg.inv(design.T @ design)
    cov = bread @ (score.T @ share.astype(float) @ score) @ bread
    return float(beta[1] / np.sqrt(cov[1, 1]))


def qap_p(pairs: pd.DataFrame, control: pd.Series, draws: int = 10_000, seed: int = 0) -> float:
    """The share of `draws` permutations of `control` across the pairs' countries whose slope lies
    at least as far from zero as the observed one, the observed counted once."""
    rho = pairs["rho"].to_numpy(float)
    observed = abs(_ols(rho, pairs["control"].to_numpy(float))[1][1])
    countries = np.array(sorted(set(pairs["a"]) | set(pairs["b"])))
    values = control.reindex(countries).to_numpy(float)
    a, b = np.searchsorted(countries, pairs["a"]), np.searchsorted(countries, pairs["b"])
    rng = np.random.default_rng(seed)
    hits = 0
    for _ in range(draws):
        shuffled = rng.permutation(values)
        hits += abs(_ols(rho, shuffled[a] * shuffled[b])[1][1]) >= observed
    return (hits + 1) / (draws + 1)
