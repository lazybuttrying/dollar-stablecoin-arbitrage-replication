"""A venue's KRW trading volume per crypto, from the lake's one-minute `candles`; other fiat books'
volume per venue from their daily or hourly ones, or from the WP panel's daily books."""
from __future__ import annotations

import pandas as pd

from core.io import prices, rawdata
from core.io.fiat import WP_DATA
from core.io.rawdata import rawdata_root

# The WP panel's exchange names that are not the lake's venue in upper case.
WP_VENUE = {"CRYPTODOTCOM": "cryptocom"}


def weekly_krw(crypto: str, venue: str, since: str) -> pd.Series:
    """KRW traded per UTC week (Monday start, labelled by it) from `since` on, the week still
    running at the book's last minute dropped. A minute whose `quote_volume` is empty, Bithumb's
    ETH, XRP, DOGE and TRX before 2024 and Upbit's LINK in 2023, takes volume x close, within
    0.5% of `quote_volume` where both exist."""
    book = prices._book(crypto, "krw", venue)
    frame = rawdata.sql(f"""
        select date_trunc('week', ts) monday,
               sum(coalesce(quote_volume, volume * close)) krw, max(max(ts)) over () last_minute
        from lake.candles
        where {book} and freq = '1min' and ts >= '{since}' group by 1 order by 1""").df()
    if frame.empty:
        raise FileNotFoundError(f"no one-minute book for {crypto}/krw/{venue}")
    monday = pd.DatetimeIndex(frame["monday"]).tz_convert(None)
    last = pd.DatetimeIndex(frame["last_minute"]).tz_convert(None)[0]
    complete = monday + pd.Timedelta(days=7, minutes=-1) <= last
    return pd.Series(frame["krw"].values, index=monday)[complete]


def daily_krw_all(venue: str, since: str) -> pd.DataFrame:
    """KRW traded per UTC day, one column per crypto the venue holds a one-minute KRW book for, from
    `since` on, the day still running at the lake's last minute dropped; minutes as in `weekly_krw`."""
    frame = rawdata.sql(f"""
        select date_trunc('day', ts) midnight, asset, sum(coalesce(quote_volume, volume * close)) krw,
               max(max(ts)) over () last_minute
        from lake.candles
        where venue = '{venue}' and quote = 'krw' and freq = '1min' and ts >= '{since}'
        group by 1, 2""").df()
    last = pd.DatetimeIndex(frame["last_minute"]).tz_convert(None)[0]
    frame["midnight"] = pd.DatetimeIndex(frame["midnight"]).tz_convert(None)
    frame = frame[frame["midnight"] + pd.Timedelta(days=1, minutes=-1) <= last]
    return frame.pivot(index="midnight", columns="asset", values="krw").fillna(0.0)


def daily_venues(asset: str, quote: str, venues: tuple[str, ...], since: str, until: str,
                 freq: str = "daily") -> pd.DataFrame:
    """`quote` traded per UTC day on each venue's `asset`/`quote` book in [since, until), volume x
    close summed over its `freq` bars, one column per venue in `venues`' order; a day a venue held
    no book is a zero."""
    names = ", ".join(f"'{v}'" for v in venues)
    frame = rawdata.sql(f"""
        select date_trunc('day', ts) ts, venue, sum(volume * close) traded from lake.candles
        where asset = '{asset}' and quote = '{quote}' and freq = '{freq}' and venue in ({names})
          and ts >= '{since}' and ts < '{until}'
        group by 1, 2""").df()
    missing = set(venues) - set(frame["venue"])
    if missing:
        raise FileNotFoundError(f"no {freq} {asset}/{quote} book for {sorted(missing)}")
    frame["ts"] = pd.DatetimeIndex(frame["ts"]).tz_convert(None)
    return frame.pivot(index="ts", columns="venue", values="traded").reindex(columns=list(venues)).fillna(0.0)


def daily_wp_venues(asset: str, fiat: str, venues: tuple[str, ...], since: str, until: str) -> pd.DataFrame:
    """`fiat` traded per UTC day on each venue's `asset`/`fiat` book in the WP panel (CryptoCompare's
    daily books, to 2025-09) in [since, until), volume x close, columns as in `daily_venues`; the
    panel's datasets repeat some books' days, each kept once."""
    rows = pd.read_parquet(rawdata_root() / WP_DATA, columns=["date", "close", "volume", "Exchange"],
                           filters=[("Pair", "==", asset.upper()), ("currency", "==", f"{fiat.upper()}-FX")])
    rows = rows[(rows["date"] >= since) & (rows["date"] < until)].drop_duplicates(["Exchange", "date"])
    rows["venue"] = rows["Exchange"].map(lambda name: WP_VENUE.get(name, name.lower()))
    missing = set(venues) - set(rows["venue"])
    if missing:
        raise FileNotFoundError(f"no {asset}/{fiat} book in the WP panel for {sorted(missing)}")
    rows["traded"] = rows["volume"] * rows["close"]
    frame = rows.pivot(index="date", columns="venue", values="traded")
    frame.index = pd.DatetimeIndex(frame.index)
    return frame.reindex(columns=list(venues)).fillna(0.0)
