"""Each premium's change on BTC's and USDT's own Upbit legs in BTC, t_target's controls and fee
dummy on the bin, every column on the bins all of them share: the hour by default, a shorter bin
from the minute books and the transfers themselves."""
from __future__ import annotations

import functools

import numpy as np
import pandas as pd
import statsmodels.api as sm
from linearmodels.iv import IV2SLS

from core.frames.panel import WINSOR
from core.io import fiat, prices, upbit
from core.io.onchain import FEE_DISCOUNTS, MINUTE_END
from core.stats import iv, target

# Martial law in force, 2024-12-03 22:27 to 2024-12-04 04:30 KST: its hours carry a premium many sds
# out, and on the hour they swamp the fit. Their bins are left out, not the day; a winsorized fit
# keeps them, its clipping taming them instead.
MARTIAL_LAW = (pd.Timestamp("2024-12-03 13:27"), pd.Timestamp("2024-12-03 19:30"))
END = pd.Timestamp(MINUTE_END) + pd.Timedelta("1D")
# Newey-West on the bin: Bartlett weights over three bins.
COV = {"cov_type": "kernel", "kernel": "bartlett", "bandwidth": 3}
# Griffin and Shams's volatility, "calculated using hourly returns over the previous 24 hours": 24
# bins at any bin, so 240 minutes at ten.
TRAILING = 24
AHEAD = 3   # bins in a lagged column's outcome, t to t+2


def _step(freq: str) -> pd.Timedelta:
    return pd.Timedelta(pd.tseries.frequencies.to_offset(freq).nanos)


def in_martial_law(index: pd.DatetimeIndex, freq: str) -> np.ndarray:
    """The tz-naive UTC `freq` bins, labelled by their start, that overlap martial law's hours."""
    return (index + _step(freq) > MARTIAL_LAW[0]) & (index <= MARTIAL_LAW[1])


def _premium(prem: str, freq: str, span: tuple[pd.Timestamp, pd.Timestamp], venue: str = "upbit",
             winsor: bool = False, fx_print: bool = False) -> pd.DataFrame:
    """With `winsor`, martial law's bins stay in and, within `span`, the change and its sigma (of the
    change as it came) are clipped over `span` before the outcome and the lags take them. With
    `fx_print`, a shorter bin of K or D needs a USD/fiat print: the level is carried from the last
    bin with one and a bin without one left out."""
    fx_only = fx_print and freq != "h" and prem in ("K", "D")
    if freq == "h":
        level = prices.premium_hourly_carried(venue, prem).dropna()
    else:
        lo, hi = span[0].tz_localize("UTC"), END.tz_localize("UTC")
        minutes = (fiat.dollar_minutes(venue, lo, hi) if prem == "D"
                   else fiat.btc_premium_minutes(venue, lo, hi) if prem == "K" and venue in fiat.BTC_PRICED
                   else prices.premium_minutes(venue, prem, lo, hi)).astype(float)
        level = minutes.resample(freq).last()
        if fx_only:
            level = level.where(fiat.fx_printed(fiat.BOOKS[venue].fiat, level.index, freq))
        level = level.ffill()
    level.index = level.index.tz_convert(None)
    masked = fiat.BOOKS[venue].fiat == "KRW" and not winsor
    if masked:
        level = level.mask(in_martial_law(level.index, freq))
    frame = pd.DataFrame({"Prem": level, "dPrem": level.diff()})
    window = TRAILING * _step(freq)
    frame["sigma"] = frame["dPrem"].rolling(window, min_periods=TRAILING // 2).std()
    # A bin whose sigma window reaches into martial law's hours is left out too.
    if masked:
        reach = pd.Series(in_martial_law(level.index, freq), index=level.index).astype(float)
        frame["sigma"] = frame["sigma"].mask(reach.rolling(window).max() > 0)
    if winsor:
        frame = frame.loc[span[0]:span[1] - _step(freq)].copy()
        frame["dPrem"], frame["sigma"] = clipped(frame["dPrem"]), clipped(frame["sigma"])
    # Griffin and Shams's outcome, the mean change over the bin and the next two, Code.do line 291,
    #     gen fret=(ret+f.ret+f2.ret)/3
    ahead = [frame["dPrem"].shift(-k, freq=_step(freq)).reindex(frame.index) for k in range(AHEAD)]
    frame["fPrem"] = pd.concat(ahead, axis=1).mean(axis=1, skipna=False)
    frame = iv.lag_controls(frame)
    if fx_only:
        frame = frame[fiat.fx_printed(fiat.BOOKS[venue].fiat, frame.index, freq)]
    return frame


_premium_once = functools.lru_cache(maxsize=8)(_premium)


def on_premium(series: pd.Series, prem: str, freq: str,
               window: tuple[pd.Timestamp, pd.Timestamp] | None = None, venue: str = "upbit",
               winsor: bool = False, fx_print: bool = False) -> pd.Series:
    """A taker-side flow on the bins `prem` has a level in, a bin without a trade a zero: for the
    fits alone, never for summary statistics."""
    bins = _premium_once(prem, freq, _span(window), venue, winsor, fx_print)["Prem"].dropna().index
    return series.reindex(bins, fill_value=0.0)


def _span(window: tuple[pd.Timestamp, pd.Timestamp] | None) -> tuple[pd.Timestamp, pd.Timestamp]:
    return window or (pd.Timestamp(target.TODAY[0]), END)


def design(prem: str, cryptos: tuple[str, ...], lag: int = 0, freq: str = "h",
           window: tuple[pd.Timestamp, pd.Timestamp] | None = None,
           winsor: bool = False, floored: bool = True) -> pd.DataFrame:
    """`prem`'s change per `freq` bin beside each crypto's own dRsv and NetSide in BTC `lag` bins
    before, negated as BTC's own leg enters ArbFlow, so `dRsv_<c>` is NIn and `NetSide_<c>`
    NSell; with `winsor`, each leg as `winsorized_leg` takes it and the premium as `_premium`;
    with `floored` off, each minute's net in both legs as it came."""
    def leg(series: pd.Series) -> pd.Series:
        return -(winsorized_leg(series, freq, lag, window) if winsor
                 else series.shift(lag, freq=freq))

    net_side = {c: on_premium(upbit.net_side_binned(c, freq, floored), prem, freq, window,
                              winsor=winsor) for c in cryptos}
    legs = pd.DataFrame({f"{name}_{c}": leg(series)
                         for c in cryptos
                         for name, series in (("dRsv", _reserve(c, freq, floored)),
                                              ("NetSide", net_side[c]))})
    return assemble(prem, legs, freq, "usdt" in cryptos, window, winsor=winsor)


def _reserve(crypto: str, freq: str, floored: bool = True) -> pd.Series:
    """dRsv per bin, other Korean venues in."""
    return upbit.reserve_net_btc_binned(crypto, freq, domestic=True, floored=floored)


def assemble(prem: str, legs: pd.DataFrame, freq: str, fee: bool,
             window: tuple[pd.Timestamp, pd.Timestamp] | None = None,
             venue: str = "upbit", winsor: bool = False, fx_print: bool = False) -> pd.DataFrame:
    """`venue`'s `prem` change per `freq` bin beside `legs`, already lagged, on the bins all of them
    have, within `window` (after Upbit's listing by default); with `fee`, the USDT/KRW fee-discount
    dummy; with `winsor` and `fx_print`, the premium as `_premium` takes them."""
    lo, hi = _span(window)
    frame = (_premium_once(prem, freq, (lo, hi), venue, winsor, fx_print).join(legs)
             .dropna(subset=["dPrem", *legs, *target.EXOG]))
    frame = frame.loc[lo:hi - _step(freq)]
    frame = frame.astype(float)
    frame["FeeDC"] = 0.0
    if fee:
        for lo, hi in FEE_DISCOUNTS:
            frame.loc[lo:pd.Timestamp(hi) + pd.Timedelta("1D") - _step(freq), "FeeDC"] = 1.0
    return frame


def flows(cryptos: tuple[str, ...]) -> tuple[str, ...]:
    return tuple(f"{leg}_{c}" for c in cryptos for leg in ("dRsv", "NetSide"))


def onchain(cryptos: tuple[str, ...]) -> tuple[str, ...]:
    """The legs a column is fitted on: each crypto's reserve change alone, no taker side."""
    return tuple(f"dRsv_{c}" for c in cryptos)


def common(columns: tuple, freq: str = "h",
           span: pd.Index | None = None) -> tuple[list[pd.DataFrame], pd.Index]:
    """Each (prem, cryptos, lag) of `columns` designed on the `freq` bins every column has,
    within `span`'s first and last bin where given (a shorter bin kept to the hours the hourly
    files cover)."""
    frames = [design(prem, cryptos, lag, freq) for prem, cryptos, lag in columns]
    bins = frames[0].index
    for frame in frames[1:]:
        bins = bins.intersection(frame.index)
    if span is not None:
        bins = bins[(bins >= span.min()) & (bins < span.max() + pd.Timedelta("1h"))]
    # Nothing winsorized, as Griffin and Shams: Code.do has no winsorizing or trimming step, and
    # their extreme hours enter as dummies instead, "top 1%, 5%, and 10% of hours with high lagged
    # flows" (Table IV, Panel C; Code.do's q_*_1perc). The legs' longest tails were the Tether
    # Treasury's own transfers, left out in flows_binned.
    return [frame.loc[bins] for frame in frames], bins


# Griffin and Shams (2020) standardize the flows alone in their Table IV, "by subtracting the mean
# and dividing by the standard deviation", Code.do lines 561-564,
#     replace `j'=(`j'-r(mean))/r(sd)
# with the return left in raw units; their Table II is per 100 BTC. A leg `fit_legs` standardizes
# is scaled within each 14 months from its column's first bin, the remainder a block of its own; a
# winsorized leg is clipped and then, as theirs, standardized over its whole window, so its
# coefficient reads per one standard deviation of the whole sample.


BLOCK_MONTHS = 14


def blocks(index: pd.DatetimeIndex) -> np.ndarray:
    first = index[0]
    months = (index.year - first.year) * 12 + index.month - first.month - (index.day < first.day)
    return np.asarray(months) // BLOCK_MONTHS


def clipped(series: pd.Series) -> pd.Series:
    """`series` clipped at its WINSOR quantiles over all of it."""
    return series.clip(series.quantile(WINSOR[0]), series.quantile(WINSOR[1]))


def winsorized_leg(series: pd.Series, freq: str, lag: int,
                   window: tuple[pd.Timestamp, pd.Timestamp] | None = None) -> pd.Series:
    """A leg within `window`, clipped and then standardized over the whole window, `lag` bins
    later: every variable of a winsorized fit is clipped before its lag, never after."""
    lo, hi = _span(window)
    leg = clipped(series[(series.index >= lo) & (series.index < hi)])
    return ((leg - leg.mean()) / leg.std()).shift(lag, freq=freq)


def fit_legs(frame: pd.DataFrame, legs: tuple[str, ...], cov: dict, outcome: str,
             whole: bool = False, extra: tuple[str, ...] = (), standardize: bool = True):
    """`outcome` in bp on the legs in standard deviations of their 14 months, or of the whole
    sample with `whole`, the controls, `extra` among them, as they are. Without `standardize` the
    legs come in sds already (`winsorized_leg`, before their lag) and enter as they are, a
    subsample keeping the whole sample's scale."""
    frame = frame.dropna(subset=[outcome])
    exog = [*extra, *target.EXOG] + (["FeeDC"] if frame["FeeDC"].any() else [])
    flows = frame[list(legs)]
    if standardize:
        block = flows.groupby(np.zeros(len(flows)) if whole else blocks(flows.index))
        flows = (flows - block.transform("mean")) / block.transform("std")
    x = sm.add_constant(frame[exog].join(flows), has_constant="add")
    return IV2SLS(frame[outcome], x, None, None).fit(**cov)


def fit(frames: list[pd.DataFrame], columns: tuple) -> list:
    """A lagged column on the mean change over its bin and the next two, as Griffin and Shams; a
    column of the same bin on that bin's change alone."""
    return [fit_legs(frame, onchain(cryptos), COV, "fPrem" if lag else "dPrem")
            for frame, (_, cryptos, lag) in zip(frames, columns)]
