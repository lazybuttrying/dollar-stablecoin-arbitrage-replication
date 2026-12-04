"""Pairwise correlations of the cryptos' Upbit flows, a lower triangle for each of own_flows'
windows, each pair over the buckets both series cover (t_taker_corr, t_drsv_corr)."""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd
import statsmodels.api as sm

from core.render import tex
from core.stats import own_flows
from core.stats.fit import stars

# Newey-West at h + 1 lags, h = 0: each pair is correlated within the same bucket.
LAGS = 1


def as_percent(rho: float) -> str:
    """A correlation in whole percent: 1.00 prints 100."""
    text = f"{rho * 100:.0f}"
    return "0" if text == "-0" else text


def _lower(flows: pd.DataFrame, method: str, percent: bool = False
           ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The correlations as text on and below the diagonal, and each pair's bucket count below it."""
    rho = flows.corr(method=method)
    seen = flows.notna().astype(int)
    both = seen.T @ seen
    lower = pd.DataFrame([[j <= i for j in range(len(rho))] for i in range(len(rho))],
                         index=rho.index, columns=rho.columns)
    text = rho.map(as_percent if percent else "{:.2f}".format)
    return text.where(lower, ""), both.where(lower & ~lower.T)


def t_stat(a: pd.Series, b: pd.Series) -> float:
    """The Newey-West t of `a`'s and `b`'s correlation over the buckets both span, as the mean
    product of their z-scores: a slope's t, one z-score on the other, swings with which of the
    two is the regressor when either has outliers."""
    both = pd.concat([a, b], axis=1).dropna()
    z = (both - both.mean()) / both.std()
    product = z.iloc[:, 0] * z.iloc[:, 1]
    fit = sm.OLS(product, np.ones(len(product))).fit(cov_type="HAC", cov_kwds={"maxlags": LAGS})
    return float(fit.tvalues.iloc[0])


def grid(window: tuple[str, str], freq: str) -> pd.DatetimeIndex:
    """Every `freq` bucket from the window's first day to the end of its last."""
    return pd.date_range(window[0], pd.Timestamp(window[1]) + pd.Timedelta(days=1), freq=freq,
                         inclusive="left")


def heading(title: str, window: tuple[str, str], after: tuple[str, str] | None = None) -> str:
    """`after` overrides which window counts as "After" the listing, own_flows.WINDOWS[0][1] by
    default -- for a caller whose own Panel A cuts the sample short of it."""
    when = "After" if window == (after or own_flows.WINDOWS[0][1]) else "Before"
    return (f"{title}. {when} the USDT/KRW listing, "
            + tex.period(pd.date_range(*window, freq="D")))


def triangle(series: Callable[[str], pd.Series], cryptos: tuple[str, ...],
             window: tuple[str, str], freq: str, min_obs: int, method: str = "pearson",
             percent: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    """One window's lower triangle, every crypto with at least `min_obs` buckets of its own in it,
    and each pair's bucket count."""
    flows = _flows(series, cryptos, window, freq)
    return _lower(flows.loc[:, flows.count() >= min_obs], method, percent)


def _flows(series: Callable[[str], pd.Series], cryptos, window: tuple[str, str],
           freq: str) -> pd.DataFrame:
    return pd.DataFrame({c.upper(): series(c).reindex(grid(window, freq)) for c in cryptos})


def starred(cells: pd.DataFrame, series: Callable[[str], pd.Series], window: tuple[str, str],
            freq: str, names: frozenset[str]) -> pd.DataFrame:
    """`triangle`'s Pearson cells for `window`, each pair holding one of `names` starred by its
    `t_stat`."""
    flows = _flows(series, [c.lower() for c in cells.columns], window, freq)
    out = cells.copy()
    for i, row in enumerate(cells.index):
        for col in cells.columns[:i]:
            if {row, col} & names:
                out.loc[row, col] += stars(t_stat(flows[row], flows[col]))
    return out


def panels(series: Callable[[str], pd.Series], cryptos: tuple[str, ...], freq: str,
           min_obs: int, method: str = "pearson",
           windows: tuple[tuple[str, tuple[str, str]], ...] | None = None,
           percent: bool = False) -> tuple[list[tuple[str, pd.DataFrame]], list[str]]:
    """Panel A after the USDT/KRW listing, Panel B before it, every crypto with at least `min_obs`
    buckets of its own in the window; and each panel's fewest and most buckets a pair. `windows`
    overrides own_flows.WINDOWS, for a caller with its own sample cutoff; `percent` prints the
    correlations in whole percent and says so in each panel's title."""
    windows = windows or own_flows.WINDOWS
    out, counts = [], []
    for title, window in windows:
        cells, both = triangle(series, cryptos, window, freq, min_obs, method, percent)
        out.append((heading(title, window, windows[0][1]) + (r" (\%)" if percent else ""), cells))
        counts += [f"{int(both.min().min()):,}", f"{int(both.max().max()):,}"]
    return out, counts
