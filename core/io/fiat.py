"""Bitcoin's premium in other local fiat currencies, following Makarov and Schoar (2020): each
currency's own exchange against Coinbase's USD price at the market rate, daily.

Each USDT/fiat book D and NetSide are read from, by id: the venue where it trades one fiat,
`<venue>_<fiat>` where it trades several. A book's price and taker sides come from the lake's
`trades_minutely` (`ticks`, the book's name there) or its one-minute `candles`, whose NetSide is
2 x taker_buy less volume. Binance's EUR book has the euro as its base: its price is inverted, and a
taker's euro buy is a USDT sell. A USD book needs no FX: its D is its price alone.

A venue's KRW trading volume per crypto, from the lake's one-minute `candles`; other fiat books'
volume per venue from their daily or hourly ones, or from the WP panel's daily books."""
from __future__ import annotations

import functools
from typing import NamedTuple

import numpy as np
import pandas as pd

from core.io import prices, rawdata
from core.io.onchain import MINUTE_END
from core.io.rawdata import rawdata_root


WP_DATA = "price/wp_data.parquet"
BTC_BOOKS = "BTC_past"
FX = "price/fx/fx-investingdotcom.parquet"
USD_BENCHMARK = "COINBASE"
# One exchange per currency, the deepest local book on file.
EXCHANGE = {"AUD": "BTCMARKETS", "BRL": "MERCADOBITCOIN", "EUR": "KRAKEN", "GBP": "COINBASE",
            "KRW": "BITHUMB", "PHP": "COINSPRO", "TRY": "BTCTURK"}
# The WP panel stops at 2025-09; KRW and EUR read their exchanges' own daily books and Barchart's
# rates instead, which run into 2026. Its investing.com rates also carry each currency's last
# quote forward to the latest currency's end, so KRW's would sit flat through 2026.
DIRECT = {"KRW": "bithumb", "EUR": "kraken"}
# Own books read from their hourly closes on UTC days: Bithumb's daily book closes on the KST day,
# nine hours off the rate and the USD leg; BtcTurk and MAX hold minute books only.
HOURLY = ("bithumb", "btcturk", "max")
BARCHART_HOURLY = "price/fx/fx-barchart-hourly.parquet"


@functools.lru_cache(maxsize=1)
def _books() -> pd.DataFrame:
    books = pd.read_parquet(rawdata_root() / WP_DATA, columns=["time", "close", "currency", "Exchange"],
                            filters=[("dataset", "==", BTC_BOOKS)])
    books["date"] = pd.to_datetime(books["time"], utc=True).dt.tz_convert(None).dt.floor("D")
    return books


def _close(currency: str, exchange: str) -> pd.Series:
    books = _books()
    rows = books[(books["currency"] == currency) & (books["Exchange"] == exchange)]
    return rows.groupby("date")["close"].last()


@functools.lru_cache(maxsize=1)
def _fx() -> pd.DataFrame:
    fx = pd.read_parquet(rawdata_root() / FX)
    fx["date"] = pd.to_datetime(fx["time"]).dt.floor("D")
    wide = (fx.sort_values("date").drop_duplicates(["date", "currency"], keep="last")
            .pivot(index="date", columns="currency", values="close"))
    return wide.reindex(pd.date_range(wide.index.min(), wide.index.max(), freq="D")).ffill()


def _direct_close(fiat: str, exchange: str) -> pd.Series:
    if exchange in HOURLY:
        hourly = prices.hourly("btc", fiat, exchange)
        utc = hourly.groupby(hourly.index.tz_convert(None).floor("D")).last()
        if exchange != "bithumb":
            return utc
        # The WP panel's Bithumb, on UTC days too, before Bithumb's hourly book starts.
        return utc.combine_first(_close(f"{fiat.upper()}-FX", "BITHUMB").loc[:utc.index.min() - pd.Timedelta(days=1)])
    book = pd.read_parquet(rawdata_root() / "price/direct-exchange/btc" / fiat / exchange
                           / "daily.parquet", columns=["date", "close"])
    return pd.Series(book["close"].astype(float).to_numpy(),
                     index=pd.DatetimeIndex(pd.to_datetime(book["date"]))).sort_index()


def _barchart_daily(currency: str) -> pd.Series:
    """The rate's last hourly close of each UTC day, local currency per USD."""
    if currency == "KRW":
        hourly = prices.fx_hourly()
    else:
        rates = pd.read_parquet(rawdata_root() / BARCHART_HOURLY,
                                columns=["timestamp", "close", "currency"],
                                filters=[("currency", "==", currency)])
        hourly = rates.set_index("timestamp")["close"]
    return hourly.groupby(hourly.index.tz_convert(None).floor("D")).last()


def premium_daily(currency: str, exchange: str | None = None) -> pd.Series:
    """Bitcoin's price in `currency` over its USD price at the day's market rate, less one: on
    `exchange`, its own book in lower case and the WP panel's in upper, by default DIRECT's, else
    EXCHANGE's."""
    exchange = exchange or DIRECT.get(currency) or EXCHANGE[currency]
    if exchange.islower():
        fx = _barchart_daily(currency) if currency in DIRECT else _fx()[currency]
        parts = (_direct_close(currency.lower(), exchange), fx,
                 _direct_close("usd", USD_BENCHMARK.lower()))
    else:
        parts = (_close(f"{currency}-FX", exchange), _fx()[currency], _close("USD", USD_BENCHMARK))
    frame = pd.concat(parts, axis=1, keys=["local", "fx", "usd"], sort=True).dropna()
    return (frame["local"] / frame["fx"] / frame["usd"] - 1).rename(currency)


# The books on disk run into October 2026, but the sample stops with September: cut here, never
# deleted from rawdata.
STOP = pd.Timestamp(MINUTE_END, tz="UTC") + pd.Timedelta("1D")


class Book(NamedTuple):
    venue: str                  # the lake's venue and the Tether Treasury counterparty's name
    fiat: str                   # the book's fiat and its minute FX's currency
    ticks: str | None = None    # its trades_minutely book, NetSide's source; None reads candles
    tick_price: bool = False    # its price from the ticks, where the lake has no candles
    fiat_base: bool = False


TICKED = {"kraken": ("EUR", "GBP", "AUD", "CAD", "CHF", "JPY"), "coinbase": ("USD", "EUR", "GBP"),
          "btcmarkets": ("AUD",), "valr": ("ZAR",), "bitso": ("BRL", "MXN", "COP", "ARS")}
# UAH left out: its minute FX prints about once a day.
BINANCE = ("TRY", "BRL", "ARS", "ZAR", "MXN", "COP", "PLN", "RON", "CZK")
BOOKS = {"upbit": Book("upbit", "KRW"), "bithumb": Book("bithumb", "KRW"),
         "btcturk": Book("btcturk", "TRY"), "max": Book("max", "TWD", "TWD-USDT"),
         **{f"{venue}_{fiat.lower()}": Book(venue, fiat, f"{fiat}-USDT", tick_price=True)
            for venue, fiats in TICKED.items() for fiat in fiats},
         "binance_eur": Book("binance", "EUR", fiat_base=True),
         **{f"binance_{fiat.lower()}": Book("binance", fiat) for fiat in BINANCE},
         "foxbit_brl": Book("foxbit", "BRL"), "coinsph_php": Book("coinsph", "PHP"),
         "hashkey_hkd": Book("hashkey", "HKD"), "indodax_idr": Book("indodax", "IDR"),
         "bitkub_thb": Book("bitkub", "THB"), "coindcx_inr": Book("coindcx", "INR")}


def _pair(book: Book) -> tuple[str, str]:
    """The candles' (asset, quote)."""
    fiat = book.fiat.lower()
    return (fiat, "usdt") if book.fiat_base else ("usdt", fiat)


def usdt_minutes(book_id: str, lo: pd.Timestamp, hi: pd.Timestamp) -> pd.Series:
    """The book's one-minute close in [lo, min(hi, STOP)), UTC, in fiat per USDT."""
    book, hi = BOOKS[book_id], min(hi, STOP)
    if book.tick_price:
        return rawdata.last_prices(book.venue, book.ticks, lo, hi)
    close = prices.minutes(*_pair(book), book.venue, lo, hi)
    return 1.0 / close if book.fiat_base else close


def dollar_minutes(book_id: str, lo: pd.Timestamp, hi: pd.Timestamp) -> pd.Series:
    """D in bp on the minutes in [lo, hi) the book prints: its USDT/fiat over USD/fiat."""
    stable, fiat = usdt_minutes(book_id, lo, hi), BOOKS[book_id].fiat
    fx = 1.0 if fiat == "USD" else prices.fx_minutes(lo, hi, fiat).reindex(stable.index)
    return ((stable / fx - 1.0) * 1e4).dropna()


def fx_printed(fiat: str, index: pd.DatetimeIndex, freq: str) -> np.ndarray:
    """Whether USD/`fiat` printed within each `freq` bin of `index` (bin starts, UTC), so not over
    the FX market's weekend or a holiday; always for the dollar, which takes no rate."""
    if fiat == "USD":
        return np.ones(len(index), dtype=bool)
    bins = prices.fx_prints(fiat).index.floor(freq).unique()
    return index.isin(bins if index.tz is not None else bins.tz_convert(None))


def _book_minutes(book_id: str, tick: str, candle: str, lo: pd.Timestamp | None = None) -> pd.Series:
    """`tick` over the book's ticks, or `candle` over its one-minute candles, per UTC minute with a
    trade before STOP (from `lo` where given), tz-naive, a minute's last row kept."""
    book = BOOKS[book_id]
    if book.ticks:
        table, at, where, value = "trades_minutely", "minute", f"book = '{book.ticks}'", tick
    else:
        asset, quote = _pair(book)
        table, at, value = "candles", "ts", candle
        where = f"asset = '{asset}' and quote = '{quote}' and freq = '1min'"
    since = f" and {at} >= '{lo.isoformat()}'" if lo is not None else ""
    frame = rawdata.sql(f"""select timezone('UTC', {at}) m, {value} v from lake.{table}
                         where venue = '{book.venue}' and {where}{since}
                           and {at} < '{STOP.isoformat()}' order by 1""").df()
    out = pd.Series(frame["v"].to_numpy(), index=pd.DatetimeIndex(frame["m"]))
    return out[~out.index.duplicated(keep="last")]


def net_side_minutes(book_id: str) -> pd.Series:
    """USDT taker buy less taker sell per UTC minute with a trade before STOP, tz-naive."""
    net = _book_minutes(book_id, "buy_qty - sell_qty", "-(2 * taker_buy - volume) * close"
                        if BOOKS[book_id].fiat_base else "2 * taker_buy - volume")
    if net.isna().all():
        raise ValueError(f"no taker sides for {book_id!r}")
    return net


def daily_volume(book_id: str, lo: pd.Timestamp, hi: pd.Timestamp) -> pd.Series:
    """USDT traded per UTC day with a trade in [lo, min(hi, STOP)), tz-naive, from the minutes
    NetSide reads: the ticks' buys and sells, or the candles' volume (the fiat's at its close where
    the fiat is the base)."""
    usdt = _book_minutes(book_id, "buy_qty + sell_qty",
                         "volume * close" if BOOKS[book_id].fiat_base else "volume", lo)
    usdt = usdt[usdt.index < hi.tz_convert(None)]
    return usdt.groupby(usdt.index.floor("D")).sum()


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
