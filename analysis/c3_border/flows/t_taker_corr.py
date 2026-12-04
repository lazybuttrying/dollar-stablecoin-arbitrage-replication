"""Whether the cryptos' Upbit taker flows move together: each pair's correlation of hourly NetSide,
BuyerInit and SellerInit in won, one table each, after Upbit's USDT/KRW listing (Panel A) and
before it (Panel B), on own_flows' windows, every crypto with its own trade ticks over the window.

-> output/tables/c3_border/flows/t_{netside,buyerinit,sellerinit}_corr
"""
import pandas as pd

from core.io import rawdata
from core.io.rawdata import group_of
from core.render import tex
from core.stats import pairwise

# Every Upbit KRW book on file, its ticks spanning both windows, then POL, whose ticks start at the
# 2024-09-05 swap (Upbit publishes none of MATIC's), then USDT, listed 7 Jun. 2024. The books
# opening in November 2025 hold two months, too few hours for a correlation, and are left out.
FULL = ("btc", "eth", "sol", "xrp", "doge", "trx", "link", "avax", "sand", "shib", "ada", "dot",
        "algo", "bch", "etc", "stx")
CRYPTOS = (*FULL, "pol", "usdt")
MIN_HOURS = 60 * 24

FLOWS = {"NetSide": ("taker net buying", r"\mathit{NetSide}_{x,t} = \textstyle\sum "
                    r"\mathit{BuyerInit}_{x,t} - \sum \mathit{SellerInit}_{x,t}"),
         "BuyerInit": ("taker buying", r"\textstyle\sum \mathit{BuyerInit}_{x,t}"),
         "SellerInit": ("taker selling", r"\textstyle\sum \mathit{SellerInit}_{x,t}")}

CAPTION = (r"Pairwise correlations of the cryptos' hourly {} at Upbit, each trade at its own "
           r"won price, summed per UTC hour, an hour with no trade inside a crypto's own ticks a "
           r"zero; the lower triangle, each pair over the hours both books span: {} to {} hours a "
           r"pair in Panel A, {} to {} in Panel B. SHIB's ticks span {}; POL's span {}, from the "
           r"MATIC swap, so it enters Panel A only, as USDT does, with no KRW book before 7 Jun. "
           r"2024.")


def spec(flow: str) -> str:
    symbol = r"\mathit{NetSide}" if flow == "NetSide" else rf"\textstyle\sum \mathit{{{flow}}}"
    return (FLOWS[flow][1] + r",\ \text{at Upbit, in KRW}" + tex.SPEC_GAP
            + r"\rho_{x,y} = \mathrm{corr}\left(" + symbol + r"_{x,t},\ " + symbol
            + r"_{y,t}\right)")


def hourly(crypto: str, flow: str) -> pd.Series:
    """`flow` every UTC hour from the crypto's first trade to its last, zero in an hour with
    none."""
    series = rawdata.won(crypto, "h")[flow]
    span = pd.date_range(series.index[0], series.index[-1], freq="h")
    return series.reindex(span, fill_value=0.0)


def table(flow: str, spans: list[str]) -> None:
    panels, counts = pairwise.panels(lambda c: hourly(c, flow), CRYPTOS, "h", MIN_HOURS)
    tex.write_panels(panels, f"t_{flow.lower()}_corr",
                     CAPTION.format(FLOWS[flow][0], *counts, *spans), spec=spec(flow),
                     group=group_of(__file__), size="scriptsize")


if __name__ == "__main__":
    spans = [tex.period(rawdata.won("shib", "D").index), tex.period(rawdata.won("pol", "D").index)]
    for flow in FLOWS:
        table(flow, spans)
