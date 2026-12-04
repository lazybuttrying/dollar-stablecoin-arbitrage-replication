"""Slide figure: Makarov and Schoar's (2020) Fig. 9 for the dollar and crypto premia on
t_dollar_share's books and DOLLAR_ONLY's USDT books, each pair's correlation of daily mean C (bitcoin
on the venue over Binance's BTC/USDT at the venue's USDT price) below the diagonal and of D above
it, each less its currency's linear trend, ordered by each currency's mean D correlation, and D's, then C's, against the pair's capital
control, the product of each country's 1 - Investment Freedom / 100 (the mean of t_dollar_share's
CONTROL_EDITIONS, reference.mean_capital_control), a tenth of the pairs tagged.

Run from the repository root: ./py analysis/c3_border/close/f_dollar_corr.py
-> output/figures/c3_border/close/dollar_corr.png (+ .csv)
"""
import functools
import itertools

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from adjustText import adjust_text

from analysis.c3_border.close.t_dollar_share import CONTROL_EDITIONS, FIRST, LAST, SAME_VENUE, binned, bitcoin, legs
from core.io import fiat, prices
from core.io.rawdata import group_of
from core.io.reference import mean_capital_control
from core.render import figure as FIG

MIN_DAYS = 30
DOT, INK, MUTED = "#2E6DA4", "#222222", "#666666"
# The deck's colors: crypto blue, dollar orange.
CRYPTO_INK, DOLLAR_INK, UPPER_CMAP = "#0050A0", "#D55E00", "Oranges"
CRYPTO, DOLLAR = r"$\mathit{Premium}^{\mathit{Crypto}}$", r"$\mathit{Premium}^{\mathit{Dollar}}$"
HIGHLIGHT = {frozenset(("KRW", "TWD"))}
# The books trade on a venue of the fiat's own country, never Binance or Kraken abroad, but by the
# user's choice Bitso's BRL (the deck's Brazil) and Kraken's EUR (the euro's deepest USDT book,
# though MiCA moved its EEA clients off USDT on 2025-03-31).
# (currency, USDT book, Heritage's country, row) where no venue in the lake trades both bitcoin and
# USDT in the fiat: D from the book alone. JPY and CHF have no domestic USDT book; Buda's USDT/COP
# opens in 2025.
DOLLAR_ONLY = (("ZAR", "valr_zar", "South Africa", "ZAR (VALR)"),)
ROWS = {row[0]: row[-1] for row in SAME_VENUE + DOLLAR_ONLY}
TAGGED = 10  # one pair in this many named


@functools.cache
def offshore() -> pd.Series:
    return binned(prices.minutes("btc", "usdt", "binance", FIRST, LAST))


def crypto(currency: str, venue: str, source: str, book: str) -> pd.Series:
    frame = pd.concat([binned(bitcoin(currency, venue, source)), offshore(),
                       binned(fiat.usdt_minutes(book, FIRST, LAST))],
                      axis=1, keys=["local", "offshore", "stable"], sort=True).dropna()
    return (frame["local"] / (frame["offshore"] * frame["stable"]) - 1) * 1e4


def detrended(days: pd.Series) -> pd.Series:
    # The more controlled currencies' D falls over the sample together; the levels' correlations
    # would count that shared drift as co-movement.
    x = (days.index - FIRST).days.to_numpy(float)
    return days - np.polyval(np.polyfit(x, days.to_numpy(), 1), x)


def daily(series: dict[str, pd.Series]) -> pd.DataFrame:
    return pd.DataFrame({currency: detrended(s.groupby(s.index.floor("1D")).mean())
                         for currency, s in series.items() if len(s)})


def daily_premia() -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """Each currency's daily mean C and D less its linear trend, and its country's capital control."""
    controls = mean_capital_control(CONTROL_EDITIONS)
    c, d, country_of = {}, {}, {}
    for currency, venue, source, book, country, _ in SAME_VENUE:
        c[currency] = crypto(currency, venue, source, book)
        d[currency], country_of[currency] = legs(currency, venue, source, book)["D"], country
    for currency, book, country, _ in DOLLAR_ONLY:
        d[currency] = fiat.dollar_minutes(book, FIRST, LAST)
        country_of[currency] = country
    d_days = daily(d)
    return daily(c), d_days, pd.Series({currency: controls[country_of[currency]] for currency in d_days})


def by_mean(corr: pd.DataFrame) -> pd.DataFrame:
    """The matrix with currencies ordered by their mean correlation with the others, highest first."""
    order = corr.where(~np.eye(len(corr), dtype=bool)).mean().sort_values(ascending=False).index
    return corr.loc[order, order]


def pairs(corr: pd.DataFrame, control: pd.Series) -> pd.DataFrame:
    return pd.DataFrame([{"a": a, "b": b, "rho": corr.loc[a, b], "control": control[a] * control[b]}
                         for a, b in itertools.combinations(corr.columns, 2)]).dropna()


def heatmap(ax, corr: pd.DataFrame, upper: pd.DataFrame | None = None) -> None:
    """`corr` on and below the diagonal; with `upper`, `corr` below and `upper` above it in a second
    palette, the diagonal's 1s on blank cells between them."""
    ones = np.ones(corr.shape, dtype=bool)
    if upper is None:
        layers = [(corr, np.tril(ones), "Blues")]
    else:
        layers = [(corr, np.tril(ones, -1), "Blues"), (upper, np.triu(ones, 1), UPPER_CMAP)]
        for i in range(len(corr)):
            ax.text(i, i, "1", ha="center", va="center", fontsize=14, color=INK)
    for values, keep, cmap in layers:
        ax.imshow(values.where(keep), cmap=cmap, vmin=0, vmax=0.8)
        for i, j in zip(*np.nonzero(keep & values.notna().to_numpy())):
            value = values.iat[i, j]
            # Without the leading zero, and smaller with a minus sign, so a value fits its cell at
            # slide size.
            text = "1" if i == j else f"{value:.2f}".replace("0.", ".", 1).replace("-", "−")
            ax.text(j, i, text, ha="center", va="center", fontsize=11 if value < 0 else 14,
                    color="white" if value > 0.5 else INK)
    ax.set_xticks(range(corr.shape[1]), corr.columns, rotation=90, fontsize=15, fontweight="bold")
    ax.set_yticks(range(corr.shape[0]), corr.index, fontsize=15, fontweight="bold")
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)


def scatter(ax, frame: pd.DataFrame, color: str = DOT, marker: str = "o",
            label: str | None = None) -> None:
    ax.scatter(frame["control"], frame["rho"], s=50, color=color, marker=marker, alpha=0.8, zorder=3,
               label=label)
    ax.set_xlabel("Capital control", fontsize=18)
    ax.set_ylabel("Correlation", fontsize=18)
    ax.tick_params(labelsize=15)
    ax.grid(alpha=0.25)
    FIG.despine(ax)


def fit_lines(ax, *series: tuple) -> None:
    """Each (pairs, fit, color)'s fit across the panel's whole width; run after every scatter."""
    lo, hi = ax.get_xlim()
    xs = np.array([lo, hi])
    for _, fit, color in series:
        ax.plot(xs, fit.params["Intercept"] + fit.params["control"] * xs, color=color, lw=2)
    ax.set_xlim(lo, hi)


def tag(ax, *series: tuple, every: int = TAGGED, **push) -> None:
    """One in `every` of each (pairs, fit, color)'s pairs named in its color: the highlighted ones,
    then those with the largest Cook's distance; run after the layout. `push` goes to adjust_text."""
    tags = []
    for frame, fit, color in series:
        named = frame.apply(lambda row: frozenset((row["a"], row["b"])) in HIGHLIGHT, axis=1)
        cook = pd.Series(fit.get_influence().cooks_distance[0], frame.index)
        shown = frame.index[named.to_numpy()].append(
            cook[~named].nlargest(round(len(frame) / every) - named.sum()).index)
        tags += [ax.text(row["control"], row["rho"], f"{row['a']}–{row['b']}", fontsize=11,
                         color=color, zorder=4) for _, row in frame.loc[shown].iterrows()]
    adjust_text(tags, x=np.concatenate([frame["control"] for frame, *_ in series]),
                y=np.concatenate([frame["rho"] for frame, *_ in series]), ax=ax,
                expand=(1.1, 1.3), force_text=(0.3, 0.5), iter_lim=2000,
                arrowprops={"arrowstyle": "-", "color": MUTED, "lw": 0.5}, **push)


def main() -> None:
    c_days, d_days, control = daily_premia()
    corr = by_mean(d_days.corr(min_periods=MIN_DAYS))
    c_corr = c_days.corr(min_periods=MIN_DAYS).reindex(index=corr.index, columns=corr.columns)
    fig, (matrix, panel) = plt.subplots(1, 2, figsize=(14, 6.3),
                                        gridspec_kw={"width_ratios": [1.3, 1]})
    heatmap(matrix, c_corr, upper=corr)
    matrix.set_yticks(range(len(corr)), [r"$\mathbf{%s}$ %s" % tuple(ROWS[currency].split(" ", 1))
                                         for currency in corr.index], fontsize=15, fontweight="normal")
    matrix.set_title(CRYPTO, loc="left", fontsize=17, color=CRYPTO_INK)
    matrix.set_title(DOLLAR, loc="right", fontsize=17, color=DOLLAR_INK)
    fits = {}
    for name, values, color, marker, label in (("D", corr, DOLLAR_INK, "o", DOLLAR),
                                               ("C", c_corr, CRYPTO_INK, "^", CRYPTO)):
        frame = pairs(values, control)
        fit = smf.ols("rho ~ control", frame).fit()
        fits[name] = frame, fit, color
        scatter(panel, frame, color, marker, label)
    fit_lines(panel, *fits.values())
    panel.legend(fontsize=14, frameon=False, loc="lower right")
    fig.tight_layout()
    tag(panel, *fits.values())
    group = group_of(__file__)
    out = FIG.save(fig, "dollar_corr", group, dpi=170, facecolor="white", bbox_inches="tight")
    stats = pd.DataFrame({f"OLS {name}": {"slope": fit.params["control"], "t": fit.tvalues["control"],
                                          "r2": fit.rsquared, "n": fit.nobs}
                          for name, (_, fit, _) in fits.items()}).T
    frame = pairs(corr, control)
    frame = frame.assign(rho_c=[c_corr.loc[a, b] for a, b in zip(frame["a"], frame["b"])])
    numbers = pd.concat([frame.set_index(frame["a"] + " & " + frame["b"])[["rho", "rho_c", "control"]],
                         stats, control.rename("capital_control").to_frame()])
    FIG.save_numbers(numbers, "dollar_corr", group)
    print(f"wrote {out}\n{corr.columns.tolist()}\n{stats.round(2).to_string()}")


if __name__ == "__main__":
    main()
