"""Table 3 at each exchange (user, 2026-12-04): t_target_legs_kimchi_regime's fit, bins and
winsorizing, one column per exchange of t_target_legs_dollar_netside_exchange's whose USDT/fiat book
keeps its taker sides, DOMESTIC's books added, which need no known wallets for NetBuy, at the
exchanges with a bitcoin book on file (`fiat.BTC_BOOKS`), in Table 5's order (`exchange.ordered`)
under Table 5's capital control and its group (`exchange.group`, user 2026-12-04): K on the book's
USDT, bitcoin's, ether's and XRP's NetBuy a bin earlier, each where the exchange keeps its taker
sides (`fiat.ALT_BOOKS` for ether and XRP) and its ticks span the window (`spans`), every row shown.
K abroad is bitcoin's local price over Binance's BTC/USDT at USD/fiat, as Upbit's. Each NetBuy in
BTC at the exchange's own BTC/fiat, as Upbit's is at its BTC/KRW (user, 2026-12-06), clipped and
standardized over the exchange's window as `bin_legs.winsorized_leg` takes it; the fee dummy
Upbit's alone.

-> output/tables/c3_border/close/t_target_legs_kimchi_netbuy_exchange_full_slide (Table 3's (1)),
   t_target_legs_kimchi_netbuy_exchange_lags_slide (its (2) and (3) as Panels A and B);
   `stats` is the paper's Table 6 Panel B, which t_dollar_share writes
"""
from __future__ import annotations

import functools

import pandas as pd

from analysis.c3_border.close import t_target_legs_dollar_netside_exchange as exchange
from analysis.c3_border.close.t_target_legs import TEN, keep
from analysis.c3_border.close.t_target_legs_dollar_netside import CONTROLS, NAMES, WINDOW, traded_premium
from analysis.c3_border.close.t_target_legs_dollar_regime import COLUMNS
from analysis.c3_border.close.t_target_legs_kimchi_regime import own_premium
from core.io import fiat, upbit
from core.io.fiat import ALT_BOOKS, BOOKS, BTC_BOOKS
from core.io.rawdata import group_of
from core.render import tex
from core.stats import bin_legs, target
from core.stats.fit import cell, coef, count

# Their candles carry no taker side, and their APIs serve the latest trades alone.
UNSIDED = frozenset({"btcturk", "indodax_idr", "bitkub_thb", "coindcx_inr"})
# Each a venue of the fiat's own country with taker sides on file (user, 2026-12-04).
DOMESTIC = ("coinbase_gbp", "bitso_ars", "bitso_cop", "foxbit_brl")
# Table 3's rows less DOGE, which no exchange abroad books with taker sides.
CRYPTOS = ("btc", "usdt", "eth", "xrp")
LEGS = {c: (rf"$\mathit{{NetBuy}}_{{{c.upper()},t-1}}$", f"NBuy_{c}") for c in CRYPTOS}
WEEK = pd.Timedelta("7D")
# The stats panel's columns, as Table 7's premia, each under its `tex.summary` key.
STATS = {"N": "N", "Mean": "Mean", "Median": "P50", "SD": "SD"}
DIGITS = 3


def spans(index: pd.DatetimeIndex, window: tuple[pd.Timestamp, pd.Timestamp]) -> bool:
    """Whether `index` runs from the window's first week into its last: a book whose ticks are still
    being fetched, or stop early, would enter a fit as zeros on every bin it lacks."""
    lo, hi = window
    return len(index) > 0 and index.min() < lo + WEEK and index.max() >= hi - WEEK


def in_btc(book: str, crypto: str, lo: pd.Timestamp, hi: pd.Timestamp) -> pd.Series:
    """The crypto's net per minute with a trade abroad, tz-naive: each minute's fiat over the
    exchange's own BTC/fiat of that minute, the last carried; bitcoin's its own amount."""
    if crypto == "btc":
        return fiat.crypto_net_side_minutes(book, crypto)
    quote = fiat.net_quote_minutes(book, crypto)
    price = fiat.btc_minutes(book, lo.tz_localize("UTC"), hi.tz_localize("UTC")).tz_convert(None)
    return quote / price.reindex(quote.index, method="ffill")


@functools.cache
def net_buy(book: str, crypto: str) -> pd.Series:
    """The crypto's NetBuy in BTC per 10 minutes with a trade over the exchange table's window,
    tz-naive, no minute floored: Upbit's as Table 3's, each minute's won over its BTC/KRW, and
    abroad `in_btc`."""
    lo, hi = WINDOW
    if book == "upbit":
        binned = upbit.net_side_binned(crypto, TEN, floored=False)
    else:
        minutes = in_btc(book, crypto, lo, hi)
        binned = minutes.groupby(minutes.index.floor(TEN)).sum()
    return binned[(binned.index >= lo) & (binned.index < hi)]


def raw_net_buy(book: str, crypto: str) -> pd.Series:
    """`net_buy` a bin earlier, neither clipped nor standardized."""
    return net_buy(book, crypto).shift(1, freq=TEN)


def printed(prem: str, book: str, index: pd.DatetimeIndex) -> pd.Series:
    """The book's `prem` in bp on `index`'s bins, each bin's last print, NaN in a bin without one."""
    if prem == "D":
        return traded_premium(book, index)
    if book == "upbit":
        return own_premium("btc", index, WINDOW)
    lo, hi = (edge.tz_localize("UTC") for edge in WINDOW)
    level = fiat.btc_premium_minutes(book, lo, hi).resample(TEN).last()
    level.index = level.index.tz_convert(None)
    return level.reindex(index)


def frame(prem: str, book: str, cryptos: tuple[str, ...], fee: bool = True) -> pd.DataFrame:
    """`prem` per 10 minutes at the book beside each of `cryptos`' NetBuy a bin earlier, over the
    exchange table's window, on the bins `prem` prints in (a carried level's zero change left out);
    with `fee`, Upbit's fee-discount dummy."""
    legs = pd.DataFrame({LEGS[c][1]: bin_legs.winsorized_leg(
        bin_legs.on_premium(net_buy(book, c), prem, TEN, WINDOW, venue=book, winsor=True), TEN, 1, WINDOW)
        for c in cryptos})
    out = bin_legs.assemble(prem, legs, TEN, fee=fee and book == "upbit", window=WINDOW, venue=book,
                            winsor=True)
    return out[printed(prem, book, out.index).notna()]


def table(frames: dict[str, pd.DataFrame], cryptos: tuple[str, ...], lag_sign: int,
          score: dict[str, float], shaded: tuple[str, ...] = CRYPTOS) -> pd.DataFrame:
    """One of Table 3's columns, the bins with the lagged change of `lag_sign`'s side of zero (0 every
    bin), one column per book under its capital-control group (`score`) and the exchange table's head,
    the NetBuys in one fit with Table 3's controls, a book fitting the NetBuys its frame carries; a
    `shaded` crypto's NetBuy cell shaded where it raises the premium significantly, a row no column
    fills dropped."""
    legs = tuple(LEGS[c] for c in cryptos)
    heads = pd.MultiIndex.from_tuples(
        [(exchange.group(score[book]), tex.bold_code(BOOKS[book].fiat), f"({NAMES[BOOKS[book].venue]})")
         for book in frames])
    rows = [*(name for name, _ in legs), *(name for name, _ in CONTROLS), target.N_ROW, target.R2_ROW]
    cols = []
    for frame_ in frames.values():
        own = tuple((name, key) for name, key in legs if key in frame_)
        res = bin_legs.fit_legs(keep(frame_, None, None, lag_sign), tuple(key for _, key in own),
                                bin_legs.COV, "fPrem", standardize=False)
        cols.append({**{name: cell(res.params[key], res.tstats[key], "+.3f") for name, key in own},
                     **{name: coef(res, key, "+.3f") for name, key in CONTROLS if key in res.params},
                     target.N_ROW: count(res), target.R2_ROW: f"{res.rsquared_adj:+.3f}"})
    body = pd.DataFrame(cols, index=heads).T.reindex(rows).fillna("")
    return tex.shade_significant([("", body[(body != "").any(axis=1)])],
                                 frozenset(LEGS[c][0] for c in shaded), "+")[0][1]


def write(frames: dict[str, pd.DataFrame], cryptos: tuple[str, ...], name: str) -> None:
    """Table 3's column (1) as `<name>_full_slide`; its columns (2) and (3), after a fall and after a
    rise, as one table's two panels, `<name>_lags_slide` (user, 2026-12-04). The columns grouped by
    capital control, a rule between groups, no row of scores (user, 2026-12-06); the full table
    shades USDT's row alone (user, 2026-12-08)."""
    group, score = group_of(__file__), exchange.controls(frames)
    (_, every), (_, fall), (_, rise) = COLUMNS
    tex.write_tabular([("", table(frames, cryptos, every, score, shaded=("usdt",)))], f"{name}_full_slide",
                      group=group, vlines=True)
    tex.write_tabular([("Panel A. After a fall", table(frames, cryptos, fall, score)),
                       ("Panel B. After a rise", table(frames, cryptos, rise, score))],
                      f"{name}_lags_slide", group=group, header_once=True, vlines=True)


@functools.cache
def frames() -> dict[str, pd.DataFrame]:
    """Each book's K `frame` in Table 5's order, K's mean breaking a tie: each crypto's NetBuy wherever
    the exchange keeps its taker sides (user, 2026-12-04) on ticks spanning the window, a book whose
    bitcoin price falls short of it left out."""
    books = (*(b for b in exchange.books() if b not in UNSIDED), *DOMESTIC)
    built = {book: frame("K", book, tuple(
        c for c in CRYPTOS if (book == "upbit" or c in ("btc", "usdt") or book in ALT_BOOKS[c])
        and spans(net_buy(book, c).index, WINDOW)))
        for book in books if book == "upbit" or book in BTC_BOOKS}
    built = {book: f for book, f in built.items() if spans(f.index, WINDOW)}
    return {book: built[book] for book in exchange.ordered(tuple(built), lambda b: built[b]["Prem"].mean())}


def stats(frames_: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """A row per book, each crypto's `raw_net_buy` on the fit's bins with a trade, its N, mean, median
    and SD, blank where the fit has no such NetBuy; no capital-control column (user, 2026-12-06)."""
    rows = {}
    for book, frame_ in frames_.items():
        bins = frame_.dropna(subset=["fPrem"]).index
        row = {}
        for c in CRYPTOS:
            name, key = LEGS[c]
            if key in frame_:
                s = tex.summary(raw_net_buy(book, c).reindex(bins), DIGITS, ar1=False, percentiles=(50,),
                                extremes=False)
                row |= {(name, stat): s[STATS[stat]] for stat in STATS}
        rows[tex.bold_code(f"{BOOKS[book].fiat} ({NAMES[BOOKS[book].venue]})")] = row
    columns = pd.MultiIndex.from_tuples([(LEGS[c][0], stat) for c in CRYPTOS for stat in STATS])
    return pd.DataFrame.from_dict(rows, orient="index").reindex(columns=columns).fillna("")


if __name__ == "__main__":
    write(frames(), CRYPTOS, "t_target_legs_kimchi_netbuy_exchange")
