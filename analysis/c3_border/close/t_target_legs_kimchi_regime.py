"""K on the five cryptos' NetBuy at Upbit 10 minutes earlier, BTC's first, fitted together:
t_target_legs_dollar_regime's columns, bins and winsorizing with the kimchi premium in D's place,
its controls K's own, on the bins K prints in (the stats table's Panel B, as
t_target_legs_dollar_netside_exchange keeps its book's). Then the fit's bins summarized as
t_target_legs_dollar_netside_exchange's stats table summarizes its own, one column per crypto,
USDC's beside USDT's though the fit leaves it out.

-> output/tables/c3_border/close/t_target_legs_kimchi_regime_slide
   t_target_legs_kimchi_regime_stats_slide (each crypto's mean daily volume, K with BTC replaced
   by each crypto but USDT, whose would be D, on the bins with a print, and each crypto's NetBuy a
   bin earlier as it came, no minute floored, BTC's too; percentiles 1, 25, 50, 75 and 99 and skewness, the latter two
   panels each with its own N)
"""
from __future__ import annotations

import pandas as pd

from analysis.c3_border.close.t_target_legs import TEN
from analysis.c3_border.close.t_target_legs_dollar_regime import CRYPTOS, VEHICLES, WINDOW, write
from core.io import prices, upbit
from core.io.onchain import EVENT_SKIP
from core.io.rawdata import group_of
from core.render import tex
from core.stats import bin_legs

# design's NetSide_<c> is the crypto's NetSell, so its NetBuy is its negative.
LEGS = tuple((rf"$\mathit{{NetBuy}}_{{{c.upper()},t-1}}$", f"NBuy_{c}") for c in ("btc", *VEHICLES))
VOLUME = "Panel A. Daily volume, denominated in thousand BTC"
PREM = r"Panel B. $\PKi{x,t}$, bp"
LEG = r"Panel C. $\mathit{NetBuy}_{x,t-1}$, denominated in BTC"
# The stats table's column per crypto: the fit's, with USDC, listed 30 Aug. 2024, after USDT.
HEADS = {c: ("", rf"\textbf{{{c.upper()}}}") for c in ("btc", "usdt", "usdc", *VEHICLES[1:])}


def daily_volume(crypto: str, window: tuple[pd.Timestamp, pd.Timestamp]) -> pd.Series:
    """The crypto's won book traded per UTC day with a trade in `window`, thousand BTC."""
    daily = upbit.volume_binned(crypto)
    return daily[(daily.index >= window[0]) & (daily.index < window[1])] / 1e3


def own_premium(crypto: str, index: pd.DatetimeIndex, window: tuple[pd.Timestamp, pd.Timestamp]) -> pd.Series:
    """K with BTC replaced by `crypto`, in bp on `index`'s bins: each bin's last minute both books
    print, NaN in a bin without one rather than carried forward as `bin_legs` carries K."""
    lo, hi = (edge.tz_localize("UTC") for edge in window)
    level = prices.crypto_premium_minutes(crypto, "upbit", lo, hi).astype(float).resample(TEN).last()
    level.index = level.index.tz_convert(None)
    return level.reindex(index)


def raw_nbuy(crypto: str) -> pd.Series:
    """The crypto's NetBuy in BTC a bin earlier, no minute floored, neither clipped nor standardized."""
    return upbit.net_side_binned(crypto, TEN, floored=False).shift(1, freq=TEN)


def opened(crypto: str, window: tuple[pd.Timestamp, pd.Timestamp]) -> pd.Timestamp:
    """The crypto's first day in the stats table: the window's, or for a book opening inside it the
    third day after its first trade, as the window starts after USDT's listing."""
    first = upbit.net_side(crypto, floored=False).index[0]
    return max(window[0], first + pd.Timedelta(days=EVENT_SKIP))


def stats(frame: pd.DataFrame, window: tuple[pd.Timestamp, pd.Timestamp]) -> list[tuple[str, pd.DataFrame]]:
    """The fit's bins from each crypto's `opened` day: its mean daily volume, then its own K but
    USDT's and its NetBuy's, percentiles 1, 25, 50, 75 and 99 and skewness, each with its own N, the
    bins with a trade."""
    kept = frame.dropna(subset=["fPrem"]).index
    starts = {c: opened(c, window) for c in HEADS}
    bins = {c: kept[kept >= starts[c]] for c in HEADS}
    columns = pd.MultiIndex.from_tuples(HEADS.values())
    daily = {c: daily_volume(c, (starts[c], window[1])) for c in HEADS}
    volume = pd.DataFrame([{"Mean": f"{daily[c].mean():,.2f}"} for c in HEADS], index=columns).T
    shape = {"percentiles": tex.PERCENTILES, "skew": True}
    prem = pd.DataFrame([tex.summary(own_premium(c, bins[c], window), 1, **shape) if c != "usdt" else {}
                         for c in HEADS], index=columns).T.fillna("")
    legs = pd.DataFrame([tex.summary(raw_nbuy(c).reindex(bins[c]), 2, **shape) for c in HEADS],
                        index=columns).T
    return [(VOLUME, volume), (PREM, prem), (LEG, legs)]


def design() -> pd.DataFrame:
    """K's design beside each crypto's NetBuy, on the bins K prints in, as the exchange table's: a
    carried level's zero change no observation."""
    frame = bin_legs.design("K", CRYPTOS, lag=1, freq=TEN, window=WINDOW, winsor=True, floored=False)
    frame = frame.assign(**{f"NBuy_{c}": -frame[f"NetSide_{c}"] for c in CRYPTOS})
    return frame[own_premium("btc", frame.index, WINDOW).notna()]


if __name__ == "__main__":
    frame, group = design(), group_of(__file__)
    write((("", frame, LEGS, "-"),), "t_target_legs_kimchi_regime", group)
    tex.write_tabular(stats(frame, WINDOW), "t_target_legs_kimchi_regime_stats_slide", group=group,
                      header_once=True)
