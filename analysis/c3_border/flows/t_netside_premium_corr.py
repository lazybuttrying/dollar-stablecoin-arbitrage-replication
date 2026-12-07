"""Whether the kimchi premium moves with the comovement t_taker_corr finds across the cryptos'
own Upbit order flow: K's daily correlation with each crypto's NetBuy, daily rather than hourly
-- the grain the slide's own flows figure draws. The pairwise matrix is before and after the
USDT/KRW listing, the after-listing sample cut short at `AFTER`'s own end rather than t_netside_corr's
(USDT and USDC have no before-listing column: Upbit printed neither book before the listing); K's own
correlation with each crypto is one row a year-long window from `YEARS_FROM`, so a reader can watch
USDT's emerge.

-> output/tables/c3_border/flows/t_netside_corr_slide (Panel A the after-listing pairwise matrix,
   Panel B K's row by year, for the slide), t_netside_corr_before_slide (the before-listing matrix,
   for the appendix)
"""
import pandas as pd

from analysis.c3_border.flows import t_taker_corr
from core.io import upbit
from core.io.onchain import EVENT_SKIP
from core.io.prices import premium_daily
from core.io.rawdata import group_of
from core.render import tex
from core.stats import own_flows, pairwise
from core.stats.fit import stars

# t_taker_corr's books and USDC, listed 30 Aug. 2024, the other dollar stablecoin Upbit trades.
CRYPTOS = (*t_taker_corr.CRYPTOS, "usdc")
MIN_DAYS = 60
MIN_DAYS_PAIR = 30
STARRED = frozenset({"BTC", "USDT"})
YEARS_FROM = "2022-06-01"
# This pair's own cutoff, a month short of own_flows.WINDOWS[0][1]'s, for a year window that ends
# on a clean month boundary.
AFTER = (own_flows.WINDOWS[0][1][0], "2026-08-31")


def daily(coin: str) -> pd.Series:
    """`coin`'s daily NetBuy in BTC, every minute kept, zero on a day with no trade, as
    t_taker_corr's hourly does; a book opening inside the tick archive (SHIB's, USDT's and USDC's
    listings, POL's swap from MATIC) without its first `EVENT_SKIP` days."""
    series = upbit.net_side(coin, floored=False)
    span = pd.date_range(series.index[0], series.index[-1], freq="D")
    # BTC's book predates the archive, so its first day is the archive's own.
    if series.index[0] > upbit.net_side("btc", floored=False).index[0]:
        span = span[EVENT_SKIP:]
    return series.reindex(span, fill_value=0.0)


def correlations(window: tuple[str, str], coins: tuple[str, ...]
                 ) -> dict[str, tuple[float, float]]:
    """K's correlation with each of `coins`' daily NetBuy in `window` and its t, over the days
    both span, a coin dropped under `MIN_DAYS`."""
    grid = pairwise.grid(window, "D")
    k = premium_daily("upbit", "K", keep_martial_law=True)["K"].reindex(grid)
    values = {}
    for coin in coins:
        flow = daily(coin).reindex(grid)
        both = pd.concat([k, flow], axis=1).dropna()
        if len(both) >= MIN_DAYS:
            values[coin.upper()] = (both.iloc[:, 0].corr(both.iloc[:, 1]),
                                    pairwise.t_stat(both.iloc[:, 0], both.iloc[:, 1]))
    return values


def year_windows(start: str, end: str) -> list[tuple[str, str]]:
    """Every full year-long window from `start` that ends by `end`."""
    windows, lo, stop = [], pd.Timestamp(start), pd.Timestamp(end)
    while (hi := lo + pd.DateOffset(years=1) - pd.Timedelta(days=1)) <= stop:
        windows.append((str(lo.date()), str(hi.date())))
        lo += pd.DateOffset(years=1)
    return windows


def k_by_year(coins: tuple[str, ...], windows: list[tuple[str, str]]) -> pd.DataFrame:
    """K's correlation with each of `coins`' daily NetBuy, one row a window, the columns ordered
    by |correlation| over the full after-listing window so USDT's emergence from the pack reads
    down a fixed column."""
    after_values = correlations(own_flows.WINDOWS[0][1], coins)
    order = sorted(after_values, key=lambda c: -abs(after_values[c][0]))
    rows = {}
    for lo, hi in windows:
        values = correlations((lo, hi), coins)
        rows[f"{lo[:7]} -- {hi[:7]}"] = {
            c: pairwise.as_percent(rho) + (stars(t) if c in STARRED else "")
            for c, (rho, t) in values.items()}
    return pd.DataFrame(rows).T.reindex(columns=order).fillna("")


if __name__ == "__main__":
    (after, before), _ = pairwise.panels(daily, CRYPTOS, "D", MIN_DAYS_PAIR,
                                         windows=(("Panel A", AFTER), own_flows.WINDOWS[1]),
                                         percent=True)
    after = (after[0], pairwise.starred(after[1], daily, AFTER, "D", STARRED))
    before = (before[0], pairwise.starred(before[1], daily, own_flows.WINDOWS[1][1], "D", STARRED))
    group, usdt = group_of(__file__), frozenset({"USDT"})
    windows = year_windows(YEARS_FROM, own_flows.WINDOWS[0][1][1])
    years = pd.date_range(windows[0][0], windows[-1][1], freq="D")
    by_year = (rf"Panel B. The kimchi premium with each crypto, year-long windows, {tex.period(years)} (\%)",
               k_by_year(CRYPTOS, windows))
    tex.write_tabular([after, by_year], "t_netside_corr_slide", group=group, shade=usdt,
                      col_shade=usdt)
    tex.write_tabular([(before[0].split(". ", 1)[1], before[1])], "t_netside_corr_before_slide",
                      group=group, shade=usdt)
