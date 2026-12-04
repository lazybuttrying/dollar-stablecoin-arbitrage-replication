"""Slide figure: Upbit's daily K and D above USDT's and BTC's NetSide and dRsv in won, each labelled
with its correlation with D, 7-day centered means, from the USDT/KRW listing.

NetSide at each trade's own price; dRsv in BTC, as upbit.reserve_net reads it, put back in won at
the day's mean BTC/KRW.

Run from the repository root: ./py analysis/slides/context/f_flows_d.py
-> output/figures/slides/context/flows_d.png, flows_d.csv (D's correlation with each flow, drawn
   7-day means and daily)
"""
from collections.abc import Callable

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as md
import matplotlib.pyplot as plt
import matplotlib.ticker as mt

from analysis.c3_border.flows.f_flows import END, INK, MUTED, SURF, USDT_LISTING, smooth
from core.io import rawdata, upbit
from core.io.prices import premium_daily
from core.io.rawdata import group_of
from core.render import figure
from core.render.labels import PREMIUM

CRYPTOS = {"usdt": ("#1baf7a", "-"), "btc": ("#eb6834", (0, (3, 1.5)))}
# D drawn wide under K's thin line, as in f_premia: the two lie on each other.
PREMIA = (("K", INK, 1.0, 3), ("D", "#2f6db5", 2.6, 2))
# The slide fits it to a fixed height, about 6.2 in drawn to 2.3 shown, so 19 pt prints near the
# slide notes' size; the width only makes room for each title and its legend on one row.
TEXT = 19
FLOWS = {"NetSide": r"$\mathit{NetSide}$ (buy − sell) (Market Intra), billion KRW",
         "dRsv": r"$\Delta\mathit{Reserve}$ (out − in) (Onchain Transfer), billion KRW"}


def won(crypto: str, days: pd.DatetimeIndex) -> pd.DataFrame:
    # Not upbit.reserve_net_won: that reads Arkham's balance alone, without Upbit's own records.
    drsv = upbit.reserve_net(crypto) * upbit.btc_krw_daily()
    netside = rawdata.won(crypto, "D")["NetSide"]
    return pd.DataFrame({"NetSide": netside.reindex(days), "dRsv": drsv.reindex(days)}) / 1e9


def in_btc_units(crypto: str, days: pd.DatetimeIndex) -> pd.DataFrame:
    """NetSide in BTC with every minute kept, unlike `f_flows.flows`'; dRsv as there."""
    return pd.DataFrame({"NetSide": upbit.net_side(crypto, floored=False).reindex(days),
                         "dRsv": upbit.reserve_net(crypto).reindex(days)})


# Each unit's flows, and the step between the flow panels' y ticks.
UNITS = {"krw": (won, 100), "btc": (in_btc_units, 500)}


def correlations(d: pd.Series, usdt: pd.DataFrame, btc: pd.DataFrame, flows: dict
                 ) -> pd.DataFrame:
    rows = {}
    for column in flows:
        series = {"USDT-BTC": usdt[column] - btc[column], "USDT": usdt[column], "BTC": btc[column]}
        for name, flow in series.items():
            rows[(column, name)] = {"rho_7d": d.corr(smooth(flow)), "rho_daily": d.corr(flow),
                                    "n": pd.concat([d, flow], axis=1).dropna().shape[0]}
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis(["flow", "series"]).round(3)


def drawn_flows(amounts: dict[str, pd.DataFrame], column: str, cryptos: tuple[str, ...]
                ) -> list[tuple[str, pd.Series, str, object]]:
    return [(crypto.upper(), smooth(amounts[crypto][column]), *CRYPTOS[crypto])
            for crypto in cryptos]


def legend(ax) -> None:
    ax.legend(loc="lower right", bbox_to_anchor=(1, 1.0), frameon=False, fontsize=TEXT - 2,
              ncol=2, handlelength=1.5, columnspacing=1.2, borderaxespad=0)


def style(ax, title: str) -> None:
    ax.axhline(0, **figure.ZERO)
    ax.set_title(title, loc="left", fontsize=TEXT, color=INK)
    figure.despine(ax)
    ax.set_facecolor(SURF)
    ax.tick_params(colors=MUTED, labelsize=TEXT - 2)
    ax.grid(axis="y", color="#ecebe7", lw=0.6)


def main(flows: dict[str, str] = FLOWS, name: str = "flows_d", corr_against: str = "D",
        end: str = END, lines: tuple[tuple, ...] = PREMIA,
        cryptos: tuple[str, ...] = tuple(CRYPTOS),
        unit: str = "krw", premium_title: str = r"$\mathit{Premium}$, bp",
        height: float | None = None, width: float = 15.5, weight: str = "normal",
        annotate: Callable[[np.ndarray], None] | None = None) -> None:
    """`lines` as `PREMIA`'s; `cryptos` the keys of `CRYPTOS` whose flows are drawn; `unit` a key
    of `UNITS`; `height` in inches, by default 2.1 a flow panel; `width` in inches, a narrower
    figure printing its text larger on a slide; `weight` the text's font weight; `annotate` draws on
    the premium and flow axes before the figure is saved."""
    with plt.rc_context({"font.weight": weight, "axes.titleweight": weight}):
        draw(flows, name, corr_against, end, lines, cryptos, unit, premium_title, height, width, annotate)


def draw(flows, name, corr_against, end, lines, cryptos, unit, premium_title, height, width,
         annotate) -> None:
    panels = list(flows.items())
    days = pd.date_range(USDT_LISTING, end, freq="D")
    load, step = UNITS[unit]
    amounts = {crypto: load(crypto, days) for crypto in CRYPTOS}
    premia = {premium_name: premium_daily("upbit", premium_name, keep_martial_law=True)[premium_name]
              .reindex(days) for premium_name, *_ in lines}
    d = premia[corr_against]
    fig, axes = plt.subplots(1 + len(panels), 1, figsize=(width, height or 2.0 + 2.1 * len(panels)),
                             sharex=True, gridspec_kw={"hspace": 0.55})
    fig.patch.set_facecolor(SURF)
    for ax in axes[2:]:
        ax.sharey(axes[1])
    for premium_name, color, lw, z in lines:
        axes[0].plot(days, premia[premium_name], color=color, lw=lw, zorder=z,
                    label=PREMIUM[premium_name])
    axes[0].yaxis.set_major_locator(mt.MultipleLocator(400))
    legend(axes[0])
    style(axes[0], premium_title)
    for ax, (column, title) in zip(axes[1:], panels):
        for label, line, color, dash in drawn_flows(amounts, column, cryptos):
            ax.plot(line.index, line, color=color, ls=dash, lw=1.5, zorder=3,
                    label=f"{label}  ρ {d.corr(line):+.2f}".strip().replace("-", "−"))
        ax.yaxis.set_major_locator(mt.MultipleLocator(step))
        legend(ax)
        style(ax, title)
    axes[-1].xaxis.set_major_locator(md.MonthLocator(bymonth=[1, 7]))
    axes[-1].xaxis.set_major_formatter(md.DateFormatter("%Y-%m"))
    axes[-1].set_xlim(USDT_LISTING, pd.Timestamp(end))
    if annotate:
        annotate(axes)
    path = figure.save(fig, name, group_of(__file__), dpi=200, facecolor=SURF,
                       bbox_inches="tight")
    plt.close(fig)
    print(path)
    print(figure.save_numbers(correlations(d, amounts["usdt"], amounts["btc"], flows),
                              name, group_of(__file__)))


if __name__ == "__main__":
    main()
