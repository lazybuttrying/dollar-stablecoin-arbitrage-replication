"""Each crypto's own Upbit flows, by OLS, outside the instrument: how a day's netflow goes with the
day's trading (t_netside_drsv) and with the crypto's own won return (t_return_drsv). Same days,
windows, HC1 errors and standardizing as t_target."""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from linearmodels.iv import IV2SLS

from core.io import prices, rawdata, upbit
from core.render import tex
from core.stats import iv, target
from core.stats.fit import coef, count

CRYPTOS = ("btc", "usdt", "eth", "xrp", "sol", "link", "avax", "trx", "doge")
# Outside the instrument there is no first stage to keep comparable to t_target's, so Panel B runs
# from the trade ticks' first day through May 2024, past t_target's own end, the month before
# Upbit's USDT/KRW listing.
PAST = (target.PAST[0], "2024-05-31")
WINDOWS = (("Panel A", target.TODAY), ("Panel B", PAST))
LISTED = "After USDT/KRW listing"
N_ROW, R2_ROW = "Observations", r"Adjusted $R^{2}$"
# The round trip's own columns, t_target_usdt's and t_target's together: BTC's own leg, then each
# vehicle, USDT first.
ROUND_TRIPS = tuple(c for c in target.COLUMNS if c[0] != "dD")

DRSV_X = r"\Delta\mathit{Reserve}_{x,t}"
NETSIDE_ROWS = ((f"${DRSV_X}$" + "\n" + r"($b$)", "dRsv"),)
RETURN_ROWS = ((f"${DRSV_X}$" + "\n" + r"($\beta$)", "dRsv"),
               (r"$\sigma_{x,t-1}$ ($\gamma_{1}$)", "sigma1"),
               (r"$r_{x,t-1}$ ($\gamma_{2}$)", "r1"),
               (r"$r_{x,t-1}\sigma_{x,t-1}$ ($\gamma_{3}$)", "r1_x_sigma1"),
               (r"$\alpha$", "const"))
RETURN_NETSIDE_ROWS = ((f"${DRSV_X}$" + "\n" + r"($\beta_{1}$)", "dRsv"),
                      (r"$\mathit{NetSide}_{x,t}$" + "\n" + r"($\beta_{2}$)", "NetSide"),
                      *RETURN_ROWS[1:])


def _own(crypto: str, window: tuple[str, str]) -> pd.DataFrame:
    """The crypto's own daily dRsv and NetSide in BTC, as target.design_btc's legs, dRsv winsorized
    within each calendar year of the window."""
    legs = {name: series.set_axis(pd.DatetimeIndex(series.index).tz_localize(None).normalize())
            for name, series in (("dRsv", upbit.reserve_net(crypto)),
                                 ("NetSide", upbit.net_side(crypto)))}
    frame = pd.DataFrame(legs).dropna().loc[slice(*window)]
    return iv.winsorize_by_year(frame, ["dRsv"])


def _won_return(crypto: str) -> pd.DataFrame:
    """The crypto's own log return on Upbit's won book, each UTC day's last trade, with its
    trailing dispersion and both lagged a day."""
    # The trade ticks NetSide is summed from, as most hourly books on file stop weeks before them;
    # the hourly book only before the ticks open (2022-05-01), for the first days' dispersion.
    price = rawdata.minutely(crypto)["price"]
    ticks = price.groupby(price.index.floor("D")).last()
    book = prices.hourly(crypto, "krw", "upbit").resample("1D").last().tz_convert(None)
    close = ticks.combine_first(book.loc[:ticks.index[0] - pd.Timedelta(days=1)])
    close = close.reindex(pd.date_range(close.index[0], close.index[-1], freq="D")).ffill()
    frame = pd.DataFrame({"r": np.log(close).diff() * 100})
    frame["sigma"] = frame["r"].rolling(f"{prices.TRAILING_DAYS}D",
                                        min_periods=prices.TRAILING_DAYS // 2).std()
    frame["r1"], frame["sigma1"] = frame["r"].shift(1), frame["sigma"].shift(1)
    frame["r1_x_sigma1"] = frame["r1"] * frame["sigma1"]
    return frame


def _fit(y: pd.Series, x: pd.DataFrame, constant: bool = True):
    x = sm.add_constant(x, has_constant="add") if constant else x
    return IV2SLS(y, x, None, None).fit(**target.COV)


def _column(res, rows) -> dict[str, str]:
    return {**{label: coef(res, key, "+.3f") if key in res.params else "--" for label, key in rows},
            N_ROW: count(res), R2_ROW: f"{res.rsquared_adj:+.3f}"}


def _panel(title: str, columns: dict[str, tuple[dict[str, str], pd.Index]], rows
           ) -> tuple[str, pd.DataFrame]:
    days = [index for _, index in columns.values()]
    frame = pd.DataFrame({head: cells for head, (cells, _) in columns.items()})
    frame = frame.reindex([label for label, _ in rows] + [N_ROW, R2_ROW]).fillna("--")
    return f"{title}. " + tex.period(days[0].append(days[1:])), frame


def _header(n: int, crypto: str) -> str:
    return rf"\makecell{{({n}) \\ {crypto.upper()}}}"


def _live(keys, window: tuple[str, str], key=lambda c: c) -> list:
    """`keys` less USDT's own before the listing, where it has no won book."""
    return [c for c in keys if not (window == PAST and key(c) in target.PAST_MISSING)]


def netside_on_drsv(wide_bp: float = 250.0, usdt_last: bool = False
                   ) -> list[tuple[str, pd.DataFrame]]:
    """Each crypto's own NetSide on its own dRsv the same day, both standardized, so no constant;
    then each window again on its days with |K| above `wide_bp`, standardized within them."""
    k = prices.premium_daily("upbit", "K", keep_martial_law=True)["K"]
    wide = k.index[k.abs() > wide_bp]
    note = rf", days with $|K_{{t}}| > {wide_bp / 100:g}\%$"
    cryptos = _usdt_last(CRYPTOS) if usdt_last else CRYPTOS
    panels = []
    for title, window, days in (("Panel A", target.TODAY, None), ("Panel B", PAST, None),
                                ("Panel C", target.TODAY, wide), ("Panel D", PAST, wide)):
        cols = {}
        for n, crypto in enumerate(_live(cryptos, window), 1):
            own = _own(crypto, window)
            own = own if days is None else own.loc[own.index.intersection(days)]
            z = iv.standardise(own, ["NetSide", "dRsv"])
            res = _fit(z["NetSide"], z[["dRsv"]], constant=False)
            cols[_header(n, crypto)] = (_column(res, NETSIDE_ROWS), z.index)
        head, table = _panel(title, cols, NETSIDE_ROWS)
        panels.append((head + (note if days is not None else ""), table))
    return panels


def listed(panel: tuple[str, pd.DataFrame]) -> tuple[str, pd.DataFrame]:
    """A panel titled by the listing rather than its days, as the slides name it."""
    return f"{WINDOWS[0][0]}. {LISTED}", panel[1]


def _usdt_last(keys, key=lambda c: c) -> tuple:
    """USDT, absent before its listing, last, so both windows' columns number alike."""
    return tuple(sorted(keys, key=lambda c: key(c) == "usdt"))


def return_on_drsv(usdt_last: bool = False, netside: bool = False
                   ) -> list[tuple[str, pd.DataFrame]]:
    """Each crypto's own won return on its own dRsv the same day, its own lagged return and
    dispersion as W, every variable standardized; `netside` puts its own NetSide beside dRsv."""
    exog = ["sigma1", "r1", "r1_x_sigma1"]
    flows, rows = (["dRsv", "NetSide"], RETURN_NETSIDE_ROWS) if netside else (["dRsv"], RETURN_ROWS)
    cryptos = _usdt_last(CRYPTOS) if usdt_last else CRYPTOS
    panels = []
    for title, window in WINDOWS:
        cols = {}
        for n, crypto in enumerate(_live(cryptos, window), 1):
            frame = _won_return(crypto).join(_own(crypto, window)[flows], how="inner").dropna()
            z = iv.standardise(frame, ["r", *flows, *exog])
            cols[_header(n, crypto)] = (_column(_fit(z["r"], z[[*flows, *exog]]), rows), z.index)
        panels.append(_panel(title, cols, rows))
    return panels


def on_legs(frame: pd.DataFrame, flows: tuple[str, ...], cov: dict = target.COV):
    """The frame's premium change on `flows` by OLS, t_target's controls and fee dummy, and its
    days."""
    z, exog = target._standardised(frame, flows)
    return IV2SLS(z["dPrem"], exog.join(z[list(flows)]), None, None).fit(**cov), z.index

