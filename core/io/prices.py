"""Prices, FX, and the three premia: K = D + C to first order.

K  BTC/KRW over the FX-converted Binance BTC/USDT book     the kimchi premium
D  USDT/KRW over the interbank rate                        the dollar leg, the won's premium
C  BTC/KRW over Binance BTC/USDT x the venue's USDT/KRW    the crypto leg, the gap between cryptos

C is what a round trip through cryptos earns and D what it hands back on the way out: a desk that
sells BTC in Korea and leaves through USDT/KRW earns C and gives D up at the won's border.
"""
from __future__ import annotations

import functools
import re

import pandas as pd

from core.io import rawdata

MARTIAL_LAW = "2024-12-03"   # four hours of it carry a premium many sds out; the day is dropped
TRAILING_DAYS = 20           # the window every trailing sigma uses

# A DAILY INDEX IS TZ-NAIVE, EACH ENTRY THE UTC DAY IT COVERS; hourly and finer stay UTC-aware. A
# naive day meeting an aware one fails silently (isin, drop and reindex match nothing), so every
# daily resample of an hourly book converts with tz_convert(None) before it meets another day.


# Book names and currencies go into SQL literals.
SEGMENT = re.compile(r"[a-z0-9][a-z0-9._-]*\Z")
CURRENCY = re.compile(r"[A-Z]{3}\Z")
_GRAINS = ("hourly", "10min", "5min", "1min")


def _series(query: str) -> pd.Series:
    frame = rawdata.sql(query).df()
    index = pd.DatetimeIndex(frame["ts"]).tz_convert("UTC")
    series = pd.Series(frame["close"].values, index=index).sort_index()
    return series[~series.index.duplicated(keep="last")]


def _book(target: str, fiat: str, exchange: str) -> str:
    if not all(SEGMENT.match(s) for s in (target, fiat, exchange)):
        raise ValueError(f"no book can be named {target}/{fiat}/{exchange}")
    return f"asset = '{target}' and quote = '{fiat}' and venue = '{exchange}'"


def _read(target: str, fiat: str, exchange: str, grain: str, where: str = "") -> pd.Series:
    """A book's closes from the lake's `candles` (fetcher `lake.candles`, one row per file row)."""
    return _series(f"select ts, close from lake.candles "
                   f"where {_book(target, fiat, exchange)} and freq = '{grain}' {where}")


def _finest_grain(target: str, fiat: str, exchange: str) -> str | None:
    held = {g for (g,) in rawdata.sql(f"select distinct freq from lake.candles "
                                   f"where {_book(target, fiat, exchange)}").fetchall()}
    return next((g for g in _GRAINS if g in held), None)


def minutes(target: str, fiat: str, exchange: str, lo: pd.Timestamp,
            hi: pd.Timestamp) -> pd.Series:
    """The venue's one-minute close in [lo, hi), UTC."""
    where = f"and ts >= '{lo.isoformat()}' and ts < '{hi.isoformat()}'"
    return _read(target, fiat, exchange, "1min", where)


def bars(target: str, fiat: str, exchange: str, grain: str, lo: pd.Timestamp, hi: pd.Timestamp) -> pd.Series:
    """The venue's traded `grain` bars' closes in [lo, hi), UTC, by bar start (bitbank fills in the rest)."""
    if grain not in _GRAINS:
        raise ValueError(f"no {grain!r} candles")
    return _read(target, fiat, exchange, grain,
                 f"and ts >= '{lo.isoformat()}' and ts < '{hi.isoformat()}' and volume > 0")


@functools.lru_cache(maxsize=256)
def hourly(target: str, fiat: str, exchange: str) -> pd.Series:
    """The venue's hourly close. Most books are pre-built at hourly; a book that is not falls
    back to its finest grain on file, resampled to the hour."""
    grain = _finest_grain(target, fiat, exchange)
    if grain is None:
        raise FileNotFoundError(f"no book for {target}/{fiat}/{exchange}")
    series = _read(target, fiat, exchange, grain)
    return series if grain == "hourly" else series.resample("1h").last().dropna()


@functools.lru_cache(maxsize=4)
def fx_prints(currency: str = "KRW") -> pd.Series:
    """USD/`currency`'s one-minute prints, the stray quotes dropped (the lake's `fx_minutely`,
    fetcher `lake.fx`, which flags them)."""
    if not CURRENCY.match(currency):
        raise ValueError(f"no minute FX for {currency}")
    return _series(f"select ts, close from lake.fx_minutely where currency = '{currency}' and not stray")


@functools.lru_cache(maxsize=1)
def fx_hourly(currency: str = "KRW") -> pd.Series:
    """USD/`currency` hourly, forward-filled across the weekend close (the lake's `fx_hourly`)."""
    if not re.fullmatch(r"[A-Z]{3}", currency):
        raise ValueError(f"no currency code {currency!r}")
    return _series(f"select ts, close from lake.fx_hourly where currency = '{currency}'")


def close_daily(crypto: str) -> pd.Series:
    """A crypto's daily Binance USDT close, the last close carried across a day with no print."""
    return hourly(crypto, "usdt", "binance").resample("1D").last().ffill().tz_convert(None)


def usd_daily(series: pd.Series, crypto: str) -> pd.Series:
    """A crypto's own daily flow in dollars at its Binance USDT close; days before the crypto's
    first close are dropped. USDT is a dollar already."""
    if crypto == "usdt":
        return series
    return (series * close_daily(crypto).reindex(series.index)).dropna()


def krw_daily(series: pd.Series, crypto: str, venue: str) -> pd.Series:
    """A crypto's own daily flow in won at its own KRW close on `venue`, the last close carried
    across a day with no print. A day before that book starts, or a crypto the venue never lists,
    is valued at its dollar value (`usd_daily`) at the day's interbank rate instead."""
    fx = fx_hourly().resample("1D").last().tz_convert(None)
    fallback = usd_daily(series, crypto)
    fallback = fallback * fx.reindex(fallback.index, method="ffill")
    try:
        close = hourly(crypto, "krw", venue).resample("1D").last().ffill().tz_convert(None)
    except FileNotFoundError:
        return fallback.dropna()
    own = series * close.reindex(series.index)
    return own.combine_first(fallback).dropna()


def _bp(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    """`numerator` over `denominator` minus one, in basis points, on `numerator`'s index."""
    return (numerator / denominator.reindex(numerator.index) - 1.0) * 1e4


def fx_minutes(lo: pd.Timestamp, hi: pd.Timestamp, currency: str = "KRW") -> pd.Series:
    """USD/`currency` on every minute in [lo, hi), carried forward from the last print."""
    rate = fx_prints(currency)
    rate = rate[rate.index < hi]
    grid = pd.date_range(lo, hi, freq="1min", inclusive="left")
    return rate.reindex(rate.index.union(grid)).ffill().reindex(grid)


def premium_minutes(venue: str, name: str, lo: pd.Timestamp, hi: pd.Timestamp) -> pd.Series:
    """K or C in bp on the minutes in [lo, hi) the books print; D is `fiat.dollar_minutes`."""
    if name == "C":
        offshore = minutes("btc", "usdt", "binance", lo, hi) * minutes("usdt", "krw", venue, lo, hi)
        return _bp(minutes("btc", "krw", venue, lo, hi), offshore).dropna()
    assert name == "K", f"no minute premium {name}"
    return crypto_premium_minutes("btc", venue, lo, hi)


def vehicle_premium_minutes(vehicle: str, venue: str, lo: pd.Timestamp, hi: pd.Timestamp) -> pd.Series:
    """C in bp with `vehicle` as the route's currency: BTC's won price over its Binance USDT price at
    the vehicle's own won price over its Binance USDT price. USDT's is `premium_minutes`'s C."""
    offshore = (minutes("btc", "usdt", "binance", lo, hi) * minutes(vehicle, "krw", venue, lo, hi)
                / minutes(vehicle, "usdt", "binance", lo, hi))
    return _bp(minutes("btc", "krw", venue, lo, hi), offshore).dropna()


def crypto_premium_minutes(crypto: str, venue: str, lo: pd.Timestamp, hi: pd.Timestamp) -> pd.Series:
    """`crypto_premium_hourly` on one-minute books, the minutes both books print in [lo, hi)."""
    krw = minutes(crypto, "krw", venue, lo, hi)
    offshore = minutes(crypto, "usdt", "binance", lo, hi) * fx_minutes(lo, hi)
    return _bp(krw, offshore).dropna()


def crypto_premium_hourly(crypto: str, venue: str) -> pd.Series:
    """Crypto's own premium in bp: its won price over its Binance USDT price at the interbank
    rate. Needs no USDT/KRW book, so it reaches back before either venue listed one."""
    krw = hourly(crypto, "krw", venue)
    offshore = hourly(crypto, "usdt", "binance") * fx_hourly()
    return _bp(krw, offshore)


def _carried(*books: pd.Series) -> list[pd.Series]:
    """Each book on every hour all of them span, its last close carried across an hour with no
    trade, never past the earliest last close. Dropping those hours instead would keep only the
    busiest books' days."""
    grid = pd.date_range(max(b.index[0] for b in books), min(b.index[-1] for b in books),
                         freq="h")
    return [b.reindex(grid).ffill() for b in books]


def premium_hourly_carried(venue: str, name: str) -> pd.Series:
    """`premium_daily`'s `name` hourly in bp, every leg carried by `_carried`."""
    if name == "D":
        stable, fx = _carried(hourly("usdt", "krw", venue), fx_hourly())
        return _bp(stable, fx)
    if name == "C" or name == "C_usdt":
        krw, offshore, stable = _carried(hourly("btc", "krw", venue),
                                         hourly("btc", "usdt", "binance"),
                                         hourly("usdt", "krw", venue))
        return _bp(krw, offshore * stable)
    if name.startswith("C_"):
        bridge = name.removeprefix("C_")
        krw, offshore, bridge_krw, bridge_usdt = _carried(
            hourly("btc", "krw", venue), hourly("btc", "usdt", "binance"),
            hourly(bridge, "krw", venue), hourly(bridge, "usdt", "binance"))
        return _bp(krw, offshore * bridge_krw / bridge_usdt)
    crypto = "btc" if name == "K" else name
    krw, offshore, fx = _carried(hourly(crypto, "krw", venue),
                                 hourly(crypto, "usdt", "binance"), fx_hourly())
    return _bp(krw, offshore * fx)


def crypto_leg_hourly(crypto: str, venue: str, lo: pd.Timestamp, hi: pd.Timestamp) -> pd.Series:
    """A crypto's crypto leg on `venue` in [lo, hi), in bp, as the hourly mean of the minute-level
    ratio: its KRW book over Binance's crypto/USDT times the venue's own USDT/KRW book --
    `premia_hourly`'s `C`, generalized past BTC, and the mean of a ratio rather than the ratio of
    hourly closes, so a last-tick timing mismatch across the three legs does not pass for noise
    in the leg itself."""
    krw = minutes(crypto, "krw", venue, lo, hi)
    offshore = minutes(crypto, "usdt", "binance", lo, hi)
    stable = minutes("usdt", "krw", venue, lo, hi)
    frame = pd.concat({"krw": krw, "off": offshore, "stable": stable}, axis=1, sort=True).dropna()
    f = (frame["krw"] / (frame["off"] * frame["stable"]) - 1.0) * 1e4
    return f.groupby(f.index.floor("h")).mean()


def crypto_leg_gap_hourly(crypto: str, lo: pd.Timestamp, hi: pd.Timestamp) -> pd.Series:
    """`crypto_leg_hourly` at Upbit less at Bithumb, hours both venues printed."""
    return (crypto_leg_hourly(crypto, "upbit", lo, hi)
            - crypto_leg_hourly(crypto, "bithumb", lo, hi)).dropna()


@functools.lru_cache(maxsize=8)
def premia_hourly(venue: str) -> pd.DataFrame:
    """K, D and C in basis points on the venue's hourly grid. D and C exist after the listing."""
    btc = hourly("btc", "krw", venue)
    offshore = hourly("btc", "usdt", "binance")
    fx = fx_hourly()
    stable = hourly("usdt", "krw", venue)
    k = _bp(btc, offshore * fx)
    b = _bp(stable, fx)
    c = _bp(btc, offshore * stable)
    return pd.DataFrame({"K": k, "D": b, "C": c})


@functools.lru_cache(maxsize=256)
def _bridge_rate_hourly(bridge: str, venue: str) -> pd.Series:
    """The USD/KRW rate implied by `bridge`'s own arbitrage-free price: its venue KRW book over
    its Binance USDT book. A stablecoin's KRW price already is that rate, so `bridge='usdt'`
    skips the division and returns the venue's USDT/KRW book directly.
    """
    if bridge == "usdt":
        return hourly("usdt", "krw", venue)
    crypto_krw = hourly(bridge, "krw", venue)
    crypto_usdt = hourly(bridge, "usdt", "binance")
    return crypto_krw / crypto_usdt.reindex(crypto_krw.index)


@functools.lru_cache(maxsize=256)
def c_bridged_hourly(bridge: str, venue: str) -> pd.Series:
    """C in bp with the border crossed at `bridge`'s own implied rate instead of USDT/KRW.

    Bridging through BTC itself is an identity -- offshore cancels against the very rate it is
    divided by -- so BTC's C sits at zero by construction and serves as a sanity line.
    """
    btc = hourly("btc", "krw", venue)
    offshore = hourly("btc", "usdt", "binance")
    rate = _bridge_rate_hourly(bridge, venue)
    return _bp(btc, offshore * rate)


def premia_daily(venue: str) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Daily K, D and C in bp, each through `premium_daily`'s own hygiene (carried hours, the
    martial-law drop)."""
    return (premium_daily(venue, "K")["K"], premium_daily(venue, "D")["D"],
            premium_daily(venue, "C")["C"])


def premia_daily_mean(venue: str) -> pd.DataFrame:
    """K, D and C as the day's mean of its carried hours -- the level a day's flows faced on
    average. Only days on `premium_daily`'s own grid, so the martial-law day is out here too."""
    grid = premium_daily(venue, "K")["K"].dropna().index
    means = pd.DataFrame({n: premium_hourly_carried(venue, n) for n in ("K", "D", "C")})
    means = means.resample("1D").mean().tz_convert(None)
    return means.loc[means.index.intersection(grid)]


@functools.lru_cache(maxsize=32)
def premium_daily(venue: str, name: str = "K",
                  keep_martial_law: bool = False) -> pd.DataFrame:
    """Daily `name` (K, D, C; `C_<crypto>`, the crypto leg through that crypto; or a crypto ticker, that
    crypto's own premium against Binance at the interbank rate -- K itself and D are this at
    crypto='btc' and 'usdt', so any of the three reads through the one column; last hour), its
    change `d<name>`, and the trailing dispersion of that change `sigma`.

    Every leg's last close is carried across an hour with no trade (`_carried`), so a thin day
    keeps its last carried value rather than leaving. THE MARTIAL-LAW DAY IS DROPPED BEFORE THE
    CALENDAR IS LAID, so it comes back as a gap: the change into the next day is missing rather
    than a two-day move booked as one. `keep_martial_law` keeps it, as t_target does: its last
    hour falls after the decree is lifted.
    """
    hourly = premium_hourly_carried(venue, name).dropna()
    daily = pd.DataFrame({name: hourly.resample("1D").last().tz_convert(None)})
    if not keep_martial_law:
        daily = daily.drop(index=pd.Timestamp(MARTIAL_LAW), errors="ignore")
    daily = daily.reindex(pd.date_range(daily.index[0], daily.index[-1], freq="D"))
    daily[f"d{name}"] = daily[name].diff()
    daily["sigma"] = daily[f"d{name}"].rolling(f"{TRAILING_DAYS}D",
                                               min_periods=TRAILING_DAYS // 2).std()
    return daily
