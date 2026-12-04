"""Upbit's flows around its 2025 hack, won per minute: net taker buying on its own book, its
Out - In to Binance and Bybit and to Bithumb, and Bithumb's to the two where captured.

Flows are Arkham's captures (XRP's the XRP Ledger's own payments, core.io.onchain), stamped at their
block, each at the sending or receiving Korean venue's own i/KRW one-minute close, Upbit's for
its transfers with Bithumb: an Out at its own minute, an In two minutes after. Every
corridor keeps transfers of $1,000 and up alone. `legs` stamps Upbit's BTC at its departure.
"""
from __future__ import annotations

import pandas as pd

from core.io import corridors, flows_binned, prices, rawdata
from core.io.onchain import VENUES

BITHUMB_FLOWS = ("btc", "eth", "xrp", "usdt")    # no SOL capture between Bithumb and the two
MINUTE = "1min"
HOUR = pd.Timedelta(hours=1)
FLOOR_USD = 1000.0         # USDT's captures with Binance and Bybit outside the hack windows hold nothing smaller, so every corridor is cut alike


def close(crypto: str, venue: str, lo: pd.Timestamp, hi: pd.Timestamp,
          base: str = "krw") -> pd.Series:
    """`venue`'s one-minute close of `crypto` in won, or with `base='btc'` in BTC, its KRW close
    over BTC/KRW's of the same minute, each carried over a minute with no trade."""
    krw = prices.minutes(crypto, "krw", venue, lo, hi)
    if base == "krw":
        return krw
    btc = prices.minutes("btc", "krw", venue, lo, hi)
    minutes = krw.index.union(btc.index)
    return krw.reindex(minutes).ffill() / btc.reindex(minutes).ffill()


def valued(amounts: pd.Series, crypto: str, venue: str, shift: pd.Timedelta, lo: pd.Timestamp,
           hi: pd.Timestamp, base: str = "krw") -> pd.Series:
    """Each transfer in [lo, hi) at `venue`'s `crypto` close of the minute `shift` from its own,
    in `base`."""
    amounts = amounts[(amounts.index >= lo) & (amounts.index < hi)]
    when = amounts.index.floor(MINUTE) + shift
    price = close(crypto, venue, lo - HOUR, hi + HOUR, base)
    return amounts * price.reindex(when, method="ffill").to_numpy()


def above_floor(usd: pd.Series) -> pd.Series:
    """The transfers of a dollar-valued leg that are FLOOR_USD and up."""
    return usd[usd >= FLOOR_USD]


def floored(leg) -> pd.Series:
    """A leg's transfers of FLOOR_USD and up, in the crypto's own units; `leg(native)` reads it."""
    amounts, usd = leg(True), leg(False)
    assert amounts.index.equals(usd.index), "a leg's units and dollars must align row by row"
    return amounts[usd.to_numpy() >= FLOOR_USD]


def deposit_lag(crypto: str) -> pd.Timedelta:
    """Upbit's confirmations on top of a deposit's block, then its own processing, as Table A4 books it."""
    return flows_binned.CONFIRMATIONS[crypto] * flows_binned.BLOCK[crypto] + flows_binned.DEPOSIT_LAG


def per_minute(amounts: pd.Series, crypto: str, venue: str, out: bool, grid: pd.DatetimeIndex,
               hi: pd.Timestamp, base: str = "krw") -> pd.Series:
    """One leg, in the crypto's own units, per minute of `grid` in `base`."""
    w = valued(amounts, crypto, venue, pd.Timedelta(0) if out else deposit_lag(crypto), grid[0], hi, base)
    return w.groupby(w.index.floor(MINUTE)).sum().reindex(grid, fill_value=0.0)


def netflow(legs: dict[bool, pd.Series], crypto: str, venue: str, grid: pd.DatetimeIndex,
            hi: pd.Timestamp) -> pd.Series:
    """`venue`'s Out - In of `crypto`, the legs in the crypto's own units keyed by `out`, won per
    minute of `grid`."""
    return (per_minute(legs[True], crypto, venue, True, grid, hi)
            - per_minute(legs[False], crypto, venue, False, grid, hi))


def flows(crypto: str, year: int, lo: pd.Timestamp, hi: pd.Timestamp,
          departed: bool = False) -> pd.DataFrame:
    """Upbit's net taker buying of `crypto` (NetTurnover), its Out - In to the two (Netflow) and to
    Bithumb (NetflowDomestic), and Bithumb's to the two where captured (NetflowBithumb), won per
    minute; with `departed`, an Upbit BTC transfer abroad at its first mempool sighting, not its block."""
    grid = pd.date_range(lo.floor(MINUTE), hi, freq=MINUTE, inclusive="left")
    ticks = rawdata.binned(crypto, grid[0], hi, MINUTE).reindex(grid, fill_value=0.0)
    abroad = {v: {out: floored(lambda native: corridors.abroad(crypto, v, out, year, native=native,
                                                    departed=departed and v == "upbit"))
                  for out in (True, False)}
              for v in VENUES if v == "upbit" or crypto in BITHUMB_FLOWS}
    d = pd.DataFrame({"NetTurnover": ticks["NetTurnover"],
                      "Netflow": netflow(abroad["upbit"], crypto, "upbit", grid, hi)})
    if "bithumb" in abroad:
        d["NetflowBithumb"] = netflow(abroad["bithumb"], crypto, "bithumb", grid, hi)
    d["NetflowDomestic"] = netflow(
        {out: floored(lambda native: corridors.domestic(crypto, out, native))
         for out in (True, False)}, crypto, "upbit", grid, hi)
    return d


def legs(crypto: str, year: int, lo: pd.Timestamp, hi: pd.Timestamp,
         base: str = "krw") -> pd.DataFrame:
    """Upbit's gross legs of `crypto` per minute, in won or with `base='btc'` in BTC: In and Out
    with Binance and Bybit, each transfer at its departure (BTC's first mempool sighting, every
    other chain's block), and BuyerInit and SellerInit, the taker buying and selling on its own KRW
    book. In BTC, BTC's own legs are its own amounts; another crypto's won is taken over BTC/KRW's
    close of the same minute."""
    grid = pd.date_range(lo.floor(MINUTE), hi, freq=MINUTE, inclusive="left")
    ticks = rawdata.binned(crypto, grid[0], hi, MINUTE).reindex(grid, fill_value=0.0)
    moved = moves(crypto, "upbit", year, lo, hi, base)
    buy, sell = (ticks["Turnover"] + ticks["NetTurnover"]) / 2, (ticks["Turnover"] - ticks["NetTurnover"]) / 2
    if base == "btc" and crypto == "btc":
        buy, sell = ticks["buy"], ticks["sell"]
    elif base == "btc":
        per_btc = close("btc", "upbit", grid[0] - HOUR, hi).reindex(grid, method="ffill")
        buy, sell = buy / per_btc, sell / per_btc
    return moved.assign(BuyerInit=buy, SellerInit=sell)


def moves(crypto: str, venue: str, year: int, lo: pd.Timestamp, hi: pd.Timestamp,
          base: str = "krw") -> pd.DataFrame:
    """`venue`'s In and Out of `crypto` with Binance and Bybit per minute of [lo, hi), each
    transfer at its departure (BTC's first mempool sighting, every other chain's block), at the
    venue's own close, in won or with `base='btc'` in BTC."""
    grid = pd.date_range(lo.floor(MINUTE), hi, freq=MINUTE, inclusive="left")
    moved = {out: per_minute(floored(lambda native: corridors.abroad(crypto, venue, out, year,
                                                                     native=native,
                                                                     departed=crypto == "btc")),
                             crypto, venue, out, grid, hi, base)
             for out in (True, False)}
    return pd.DataFrame({"In": moved[False], "Out": moved[True]})
