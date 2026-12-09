"""D on its own USDT NetSell 10 minutes earlier, t_target_legs_dollar_slide's five columns on 10-minute
bins: at Upbit, and at each USDT/fiat book abroad on its own D (its USDT/fiat over USD/fiat
minutes; Coinbase's USDT/USD its price alone), NetSell from its ticks or its candles' taker side. Where the venue's wallets are known (Upbit,
MAX, BTC Markets, Coins.ph, VALR, Bitso, HashKey) its USDT NetIn 10 minutes earlier enters the same fit.
Issuance windows count Tether Treasury's chain swaps as issuances. The all-books table adds a sixth
column on every bin. Every fit winsorized as H3's exchange table (`bin_legs.winsorized_leg`), martial law's
hours kept.

-> output/tables/c3_border/close/t_target_legs_dollar_netside_slide (every book, six columns),
   t_target_legs_dollar_netside_books_slide (Upbit and Coinbase USDT/USD, every bin and the lagged
   change's two signs, for papers_dollar's 5.1),
   t_target_legs_dollar_netside_books_side_slide (the same two books side by side, the deck's A3),
   t_target_legs_dollar_netside_upbit_coinbase_slide (Upbit and Coinbase USDT/USD, NetIn alone, every
   bin and the lagged change's two signs),
   t_target_legs_dollar_netside_max_slide (MAX, as those, NetIn in USDT),
   t_target_legs_dollar_netside_stats_slide (their D, outcome, NetSell and NetIn as they came)
"""
from __future__ import annotations

import pandas as pd

from analysis.c3_border.close.t_target_legs import CONTROLS as LEGS_CONTROLS, DOLLAR, TEN, keep
from core.io import fiat, venue_usdt
from core.io.fiat import BOOKS
from core.io.rawdata import group_of
from core.io.treasury import after_issuance
from core.render import tex
from core.stats import bin_legs, target
from core.stats.fit import cell, coef, count

LEG = (r"$\mathit{NetSell}_{USDT,t-1}$", "NetSide_usdt")
NIN = (r"$\mathit{NetIn}_{USDT,t-1}$", "dRsv_usdt")
# The dollar deck has no vehicle j: its fee dummy is Upbit's USDT/KRW discount alone.
CONTROLS = tuple((r"$FeeDC_{t}$" if key == "FeeDC" else name, key) for name, key in LEGS_CONTROLS)
UNIT = "10 min"
SPLITS = tuple((head[1], sample) for head, *_, sample in DOLLAR)
FULL_SAMPLE = (r"\makecell{(6) \\ Full sample}", (None, 0))
LAGS = (("Full", (None, 0)), ("Lag Neg", (None, -1)), ("Lag Pos", (None, 1)))
# The paper's table reads every bin, then the lagged change's two signs, as its Tables 4 and 5.
BOOK_COLUMNS = tuple((rf"\makecell{{({n}) \\ {head}}}", sample) for n, (head, sample) in enumerate(LAGS, 1))
# Every book over Upbit's sample, from the third day after its USDT/KRW listing; a book that starts
# later or ends sooner keeps its own bins.
FIRST, LAST = pd.Timestamp(target.TODAY[0]), pd.Timestamp("2026-09-01")
WINDOW = (FIRST, LAST)
NAMES = {"upbit": "Upbit", "bithumb": "Bithumb", "btcturk": "BtcTurk", "max": "MAX", "kraken": "Kraken", "coinbase": "Coinbase",
         "binance": "Binance", "indodax": "Indodax", "bitkub": "Bitkub", "coindcx": "CoinDCX",
         "btcmarkets": "BTC Markets", "foxbit": "Foxbit", "coinsph": "Coins.ph", "hashkey": "HashKey",
         "valr": "VALR", "bitso": "Bitso"}
ABROAD = ("coinbase_usd", "max", "kraken_eur", "coinbase_eur", "binance_eur", "kraken_gbp", "coinbase_gbp",
          "btcmarkets_aud", "kraken_aud", "kraken_cad", "kraken_chf", "kraken_jpy", "foxbit_brl",
          "bitso_brl", "binance_brl", "bitso_mxn", "binance_mxn", "bitso_cop", "binance_cop",
          "bitso_ars", "binance_ars",
          "valr_zar", "binance_zar",
          "coinsph_php", "hashkey_hkd", "binance_try", "binance_pln", "binance_ron", "binance_czk")
# Table 3's books: Upbit's won book and USDT's own dollar book, where D needs no FX; MAX's in the appendix.
SLIDE, APPENDIX = ("upbit", "coinbase_usd"), ("max",)
STATS = ((r"$D_{t}$", "Prem", 1),
         (r"$\tfrac{1}{3}\sum_{k=0}^{2}\Delta D_{t+k}$", "fPrem", 2),
         (LEG[0], LEG[1], 2),
         (NIN[0], NIN[1], 2))


def traded_premium(book: str, index: pd.DatetimeIndex) -> pd.Series:
    """The book's D in bp on `index`'s bins: each bin's last print, NaN in a bin without one rather
    than carried forward as `bin_legs` carries the fit's level."""
    lo, hi = (edge.tz_localize("UTC") for edge in WINDOW)
    level = fiat.dollar_minutes(book, lo, hi).resample(TEN).last()
    level.index = level.index.tz_convert(None)
    return level.reindex(index)


def upbit(winsor: bool = False) -> pd.DataFrame:
    """Upbit's design on the bins its USDT/KRW book prints in, no minute floored, as Table regime's."""
    frame = bin_legs.design("D", ("usdt",), lag=1, freq=TEN, window=WINDOW, winsor=winsor, floored=False)
    return frame[traded_premium("upbit", frame.index).notna()]


def abroad(book: str, winsor: bool = False, in_usdt: bool = False) -> pd.DataFrame:
    """The book's D per 10 minutes beside its USDT NetSell, and its venue's NetIn where it reads a chain
    (`venue_usdt.nin_chains`), a bin earlier, negated as `bin_legs.design` negates Upbit's, no minute
    floored, on the bins the book prints in; with `winsor`, H3's winsorized legs and premium; with
    `in_usdt`, NetIn in USDT itself rather than BTC."""
    def lagged(series: pd.Series) -> pd.Series:
        return -(bin_legs.winsorized_leg(series, TEN, 1, WINDOW) if winsor
                 else series.shift(1, freq=TEN))

    net_side = bin_legs.on_premium(venue_usdt.net_side_btc_binned(book, TEN), "D", TEN, WINDOW,
                                   venue=book, winsor=winsor)
    legs = {LEG[1]: lagged(net_side)}
    venue = BOOKS[book].venue
    if venue in venue_usdt.VENUES and venue_usdt.nin_chains(venue):
        flow = venue_usdt.reserve_net_usdt_binned if in_usdt else venue_usdt.reserve_net_btc_binned
        legs[NIN[1]] = lagged(flow(venue, TEN, floored=False))
    frame = bin_legs.assemble("D", pd.DataFrame(legs), TEN, fee=False, window=WINDOW, venue=book,
                              winsor=winsor)
    return frame[traded_premium(book, frame.index).notna()]


def table(frame: pd.DataFrame, issuance: pd.Series, legs: tuple[tuple[str, str], ...],
          columns: tuple = SPLITS, standardize: bool = True) -> pd.DataFrame:
    """One column per (head, sample) of `columns` split by `issuance`, the `legs` in one fit, each in its 14
    months' sds (already, without `standardize`), a sample with no bin left blank (no Treasury
    issuance into the venue); a row no column fills dropped."""
    cols = {}
    for head, sample in columns:
        part = keep(frame, issuance, *sample)
        if part.empty:
            continue
        res = bin_legs.fit_legs(part, tuple(key for _, key in legs), bin_legs.COV, "fPrem",
                                standardize=standardize)
        cols[(UNIT, head)] = {
            **{label: cell(res.params[key], res.tstats[key], "+.3f") for label, key in legs},
            **{name: coef(res, k, "+.3f") for name, k in CONTROLS if k in res.params},
            target.N_ROW: count(res), target.R2_ROW: f"{res.rsquared_adj:+.3f}"}
    rows = [*(label for label, _ in legs), *(name for name, _ in CONTROLS), target.N_ROW,
            target.R2_ROW]
    body = pd.DataFrame(cols, columns=pd.MultiIndex.from_tuples([(UNIT, head) for head, _ in columns]))
    body = body.reindex(rows).fillna("")
    return body[(body != "").any(axis=1)]


def panel(book: str) -> str:
    return f"{NAMES[BOOKS[book].venue]} USDT/{BOOKS[book].fiat}"


def stats(frame: pd.DataFrame) -> pd.DataFrame:
    """D and the outcome in bp, NetSell and NetIn in BTC, on the bins `table`'s fits keep."""
    kept = frame.dropna(subset=["fPrem"])
    return pd.DataFrame({label: tex.summary(kept[key], digits) for label, key, digits in STATS
                         if key in kept}).T


def legs_of(frame: pd.DataFrame) -> tuple[tuple[str, str], ...]:
    return tuple(leg for leg in (LEG, NIN) if leg[1] in frame)


def panels_of(frames: dict[str, pd.DataFrame], titles: dict[str, str], books: tuple[str, ...],
              columns: tuple, standardize: bool = True) -> list[tuple[str, pd.DataFrame]]:
    return tex.shade_significant(
        [(titles[book], table(frames[book], after_issuance(frames[book].index, BOOKS[book].venue,
                                                           swaps=True), legs_of(frames[book]), columns,
                              standardize))
         for book in books], frozenset({LEG[0], NIN[0]}))


def side_by_side(frames: dict[str, pd.DataFrame], titles: dict[str, str],
                 books: tuple[str, ...], legs: tuple[tuple[str, str], ...] = (NIN,),
                 standardize: bool = True) -> list[tuple[str, pd.DataFrame]]:
    """Each book's `legs` in one fit on every bin and the lagged change's two signs, under its title,
    the books beside each other and their columns numbered on; a book missing a leg left out."""
    parts = []
    for i, book in enumerate(book for book in books if all(key in frames[book] for _, key in legs)):
        columns = tuple((rf"\makecell{{({1 + i * len(LAGS) + k}) \\ {head}}}", sample)
                        for k, (head, sample) in enumerate(LAGS))
        part = table(frames[book], None, legs, columns, standardize)
        parts.append(part.set_axis(pd.MultiIndex.from_tuples(
            [(titles[book], head) for _, head in part.columns]), axis=1))
    rows = [*(label for label, _ in legs), *(name for name, _ in CONTROLS), target.N_ROW, target.R2_ROW]
    body = pd.concat(parts, axis=1).reindex(rows).fillna("")
    return tex.shade_significant([("", body[(body != "").any(axis=1)])],
                                 frozenset(label for label, _ in legs))


if __name__ == "__main__":
    frames = {"upbit": upbit(winsor=True)} | {book: abroad(book, winsor=True) for book in ABROAD}
    titles = {"upbit": "Upbit USDT/KRW"} | {book: panel(book) for book in ABROAD}
    group = group_of(__file__)
    tex.write_tabular(panels_of(frames, titles, tuple(frames), (*SPLITS, FULL_SAMPLE), standardize=False),
                      "t_target_legs_dollar_netside_slide", group=group, header_once=True)
    tex.write_tabular(panels_of(frames, titles, SLIDE, BOOK_COLUMNS, standardize=False),
                      "t_target_legs_dollar_netside_books_slide", group=group, header_once=True)
    # The deck's Table A3 sets the two books side by side (user, 2026-12-08); the paper's stacks them.
    tex.write_tabular(side_by_side(frames, titles, SLIDE, (LEG, NIN), standardize=False),
                      "t_target_legs_dollar_netside_books_side_slide", group=group)
    tex.write_tabular(side_by_side(frames, titles, SLIDE, standardize=False),
                      "t_target_legs_dollar_netside_upbit_coinbase_slide", group=group)
    # MAX's table is H3's appendix, so in USDT as the exchange table.
    max_frames = {book: abroad(book, winsor=True, in_usdt=True) for book in APPENDIX}
    tex.write_tabular(side_by_side(max_frames, titles, APPENDIX, standardize=False),
                      "t_target_legs_dollar_netside_max_slide", group=group)
    # Summary statistics read the flows as they came, never the winsorized standardized legs.
    raw = {"upbit": upbit()} | {book: abroad(book) for book in (*SLIDE[1:], *APPENDIX)}
    tex.write_tabular([(titles[book], stats(raw[book])) for book in (*SLIDE, *APPENDIX)],
                      "t_target_legs_dollar_netside_stats_slide", group=group, header_once=True)
