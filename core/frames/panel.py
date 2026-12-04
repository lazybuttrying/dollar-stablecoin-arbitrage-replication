"""Crypto x venue x day: each crypto's own premium split into the part every crypto shares that day and
the part that is the crypto's own, beside the crypto's exchange-wide netflow."""
from __future__ import annotations

import functools

import pandas as pd

from core.io import hacks, prices
from core.io.onchain import END, VENUES, crypto_net

# SAND is left out: its Bithumb gap reaches -1,574 bp in 2026 and alone sets that year's dispersion.
CRYPTOS = ("btc", "eth", "xrp", "trx", "doge", "sol", "link", "avax", "shib", "eos")
START = "2019-01-01"
MIN_CRYPTOS = 3        # fewer, and the other cryptos are one crypto, not the day's market
WINSOR = (0.01, 0.99)


def _premium_daily(crypto: str, venue: str) -> pd.Series | None:
    try:
        hourly = prices.premium_hourly_carried(venue, crypto)
    except FileNotFoundError:
        return None
    means = hourly.groupby(hourly.index.floor("D").tz_convert(None)).mean()
    means = means.drop(index=pd.Timestamp(prices.MARTIAL_LAW), errors="ignore")
    return means.loc[START:END]


def _flow_daily(crypto: str, venue: str) -> pd.Series | None:
    """Crypto leaving the venue less crypto arriving, in the crypto's own units, from whichever
    source covers it: the XRP Ledger for XRP, Hyperion for EOS, Arkham's reserve otherwise."""
    try:
        return crypto_net(crypto, venue)
    except (KeyError, ValueError):
        return None


def _scaled(flow: pd.Series) -> pd.Series:
    """Winsorized, then in standard deviations of the crypto's own flow at the venue that year: a
    crypto's units, and its flow's size, say nothing about another's."""
    by_year = flow.groupby(flow.index.year)
    lo, hi = by_year.transform("quantile", WINSOR[0]), by_year.transform("quantile", WINSOR[1])
    clipped = flow.clip(lo, hi)
    return clipped.groupby(clipped.index.year).transform(lambda s: (s - s.mean()) / s.std())


def shut_periods(crypto: str, venue: str) -> list[tuple[pd.Timestamp, pd.Timestamp, str]]:
    """Each run of UTC days the crypto's rail at the venue stood shut, first and last day, by a
    hack (halt day to reopening day; a crypto the timetable does not name reopens with the last
    one) or by the venue's notice of that crypto alone. No arbitrage can reach the crypto then,
    so the day says nothing of how its gap closes."""
    events = hacks.hacks() if venue == "upbit" else (hacks.bithumb_2019(),)
    out = [(hacks.own_halt(h, crypto).floor("D").tz_convert(None),
            h.reopen.get(crypto, max(h.reopen.values())).floor("D").tz_convert(None), "hack")
           for h in events]
    return out + [(lo, hi, "notice") for lo, hi in hacks.stops(crypto, venue)]


def _shut_days(crypto: str, venue: str) -> pd.DatetimeIndex:
    days = [pd.date_range(lo, hi, freq="D") for lo, hi, _ in shut_periods(crypto, venue)]
    return days[0].append(days[1:]).unique()


def _consecutive_lag(series: pd.Series) -> pd.Series:
    daily = series.asfreq("D")
    return daily.shift(1).reindex(series.index)


@functools.cache
def frame() -> pd.DataFrame:
    """One row per crypto, venue and day with K, the other cryptos' mean Kbar, the gap KDev between
    them, and the scaled flow with its lag. A crypto's shut days are left out, from the crypto's own
    row and from every other crypto's Kbar alike.

    Kbar is the mean premium of the venue's other cryptos that day, so KDev = K - Kbar is
    how far the crypto's premium sits above the rest; read off the cryptos, it needs no USDT/KRW book and runs
    from 2019.
    """
    rows = []
    for venue in VENUES:
        for crypto in CRYPTOS:
            k = _premium_daily(crypto, venue)
            if k is None:
                continue
            shut = _shut_days(crypto, venue)
            one = pd.DataFrame({"K": k[~k.index.isin(shut)]})
            flow = _flow_daily(crypto, venue)
            if flow is not None:
                flow = flow.loc[START:END].dropna()
                one["dRsv"] = _scaled(flow[~flow.index.isin(shut)])
            rows.append(one.assign(crypto=crypto, venue=venue).rename_axis("day").reset_index())
    out = pd.concat(rows, ignore_index=True)
    day = out.groupby(["venue", "day"])["K"]
    n = day.transform("size")
    out["Kbar"] = (day.transform("sum") - out["K"]) / (n - 1)
    out = out[n >= MIN_CRYPTOS].copy()
    out["KDev"] = out["K"] - out["Kbar"]
    out = out.sort_values(["crypto", "venue", "day"]).reset_index(drop=True)
    for col in ("dRsv", "KDev"):
        out[f"{col}1"] = pd.concat(
            _consecutive_lag(g.set_index("day")[col]).set_axis(g.index)
            for _, g in out.groupby(["crypto", "venue"]))
    return out
