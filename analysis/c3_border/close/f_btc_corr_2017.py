"""Slide figure: Makarov and Schoar's (2020) Fig. 9 on the bitcoin premium C, 2017-2018, before
USDT/fiat books: bitcoin on a venue of the fiat's own country (fiat.premium_daily; Bithumb's hourly
book from 17 Aug 2017, the WP panel's Bithumb before it; BtcTurk's and MAX's minute books, MAX from
April 2018) over Coinbase's BTC/USD at the day's rate, on UTC days. CAD (Kraken only) and UAH (EXMO)
have no domestic book, THB and CZK under three months. Each pair's correlation of daily C as a
matrix, ordered by each currency's mean correlation, and against the pair's capital control, the
product of each country's 1 - Investment Freedom / 100 (Heritage 2018, reference.capital_control; EUR
as the euro area's median member), a fifth of the pairs tagged.

Run from the repository root: ./py analysis/c3_border/close/f_btc_corr_2017.py
-> output/figures/c3_border/close/btc_corr_2017.png (+ .csv)
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import statsmodels.formula.api as smf

from analysis.c3_border.close.f_dollar_corr import DOT, MIN_DAYS, by_mean, fit_lines, heatmap, pairs, scatter, tag
from core.io import fiat
from core.io.rawdata import group_of
from core.io.reference import EURO, capital_control
from core.render import figure as FIG

EDITION = 2018
FIRST, LAST = pd.Timestamp("2017-01-01"), pd.Timestamp("2018-12-31")
# (currency, bitcoin's exchange for fiat.premium_daily, Heritage's country)
DOMESTIC = (
    ("KRW", "bithumb", "South Korea"),
    ("TWD", "max", "Taiwan"),
    ("TRY", "btcturk", "Turkey"),
    ("EUR", "BITSTAMP", EURO),
    ("GBP", "COINBASE", "United Kingdom"),
    ("AUD", "BTCMARKETS", "Australia"),
    ("JPY", "BITFLYER", "Japan"),
    ("BRL", "MERCADOBITCOIN", "Brazil"),
    ("MXN", "BITSO", "Mexico"),
    ("INR", "UNOCOIN", "India"),
    ("ZAR", "LUNO", "South Africa"),
)
# MAX opened on 21 Feb 2018 and traded in 8 minutes that month and 450 the next; from April, a
# thousand or more a month.
OPENS = {"TWD": pd.Timestamp("2018-04-01")}


def premium(currency: str, exchange: str) -> pd.Series:
    """C in bp on the sample's UTC days."""
    return fiat.premium_daily(currency, exchange).loc[OPENS.get(currency, FIRST):LAST] * 1e4


def daily_c() -> tuple[pd.DataFrame, pd.Series]:
    """Each currency's daily C, and its country's capital control."""
    controls = capital_control(EDITION)
    days = pd.DataFrame({currency: premium(currency, exchange) for currency, exchange, _ in DOMESTIC})
    return days, pd.Series({currency: controls[country] for currency, _, country in DOMESTIC})


def main() -> None:
    days, control = daily_c()
    corr = by_mean(days.corr(min_periods=MIN_DAYS))
    frame = pairs(corr, control)
    fit = smf.ols("rho ~ control", frame).fit()
    fig, (left, right) = plt.subplots(1, 2, figsize=(14, 6.3),
                                     gridspec_kw={"width_ratios": [1.3, 1]})
    heatmap(left, corr)
    scatter(right, frame)
    fit_lines(right, (frame, fit, DOT))
    fig.tight_layout()
    # Pushed harder off the dots, which AUD–JPY's tag otherwise sits on.
    tag(right, (frame, fit, DOT), every=5, force_static=(0.6, 1.2))
    group = group_of(__file__)
    out = FIG.save(fig, "btc_corr_2017", group, dpi=170, facecolor="white", bbox_inches="tight")
    stats = pd.Series({"slope": fit.params["control"], "t": fit.tvalues["control"],
                       "r2": fit.rsquared, "n": fit.nobs}, name="OLS")
    numbers = pd.concat([frame.set_index(frame["a"] + " & " + frame["b"])[["rho", "control"]],
                         stats.to_frame().T, control.rename("capital_control").to_frame()])
    FIG.save_numbers(numbers, "btc_corr_2017", group)
    print(f"wrote {out}\n{corr.columns.tolist()}\n{stats.round(2).to_string()}")


if __name__ == "__main__":
    main()
