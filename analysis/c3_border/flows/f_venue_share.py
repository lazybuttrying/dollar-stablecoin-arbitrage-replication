"""Each venue's share of the monthly value traded on USDT and BTC, in USD (Jan. 2024 -- Sep. 2026)
above and in EUR (Jan. 2024 -- Sep. 2025) below, USDT left, BTC right, every panel on the USD months,
one legend for every venue drawn, a book counting from its listing; slides_dollar's and
papers_dollar's appendix.
USD: every venue with a USD book whose daily candles are on file (fetcher exchange.usd_daily, BTC/USD's
Coinbase, Bitstamp and Bitfinex from before). Bitfinex's USDT/USD is not on file, its API unreachable
from here; Gemini, LMAX, OSL and Niza.io serve no history back to 2024 and P2PB2B none to Korea; KuCoin,
MEXC, HTX, Luno and LBank hold no USD book.
EUR: the venues with 1% or more of the pair's euros over the window: the WP panel's daily books
(CryptoCompare, to 2025-09), the books it lacks from each venue's own daily candles (fetcher
exchange.eur_daily) and Binance's USDT/EUR from its hourly book. Under 1%: USDT/EUR at Bybit, OKX,
KuCoin, Crypto.com, EXMO, CEX.IO, Coinmate, Tothemoon and Bybit EU; BTC/EUR at Crypto.com, Bitget,
Bybit, Bullish, KuCoin, EXMO, Coinmate, One Trading, CEX.IO and Bybit EU. Bit2Me's API serves no
USDT/EUR days from 2024-05-30 to 2024-11-25, so its share is zero then. Bitvavo's USDT/EUR (delisted
2025-01-31) is served by no source; Bitfinex and Zonda are unreachable from here, Gemini serves a year
back only, LMAX and Niza.io no history.

-> output/figures/c3_border/flows/f_venue_share.png, .csv
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from analysis.c3_border.flows.f_krw_value_share import COLORS, INK, SURF, stack
from core.io import volume
from core.io.rawdata import group_of
from core.render import figure

START, UNTIL, EUR_UNTIL = "2024-01-01", "2026-10-01", "2025-10-01"
NAMES = {"coinbase": "Coinbase", "kraken": "Kraken", "bitstamp": "Bitstamp", "cryptocom": "Crypto.com",
         "binanceus": "Binance.US", "bitfinex": "Bitfinex", "okx": "OKX", "binance": "Binance",
         "bullish": "Bullish", "bybit": "Bybit", "bitget": "Bitget", "gateio": "Gate", "hashkey": "HashKey",
         "whitebit": "WhiteBIT", "bitso": "Bitso", "cexio": "CEX.IO", "bitvavo": "Bitvavo", "mexc": "MEXC",
         "bit2me": "Bit2Me", "tothemoon": "Tothemoon"}
# f_krw_value_share's six, then fourteen more apart from them; the EUR panels' own venues last.
COLOR = dict(zip(NAMES, [*COLORS[:6], "#3d3d3a", "#e377c2", "#8c564b", "#17becf", "#bcbd22", "#98df8a",
                         "#a6cee3", "#cab2d6", "#666666", "#fb9a99", "#2ca02c", "#843c39", "#a6761d", "#ffe119"]))
# The books the deck reads (t_dollar_share; Coinbase's EUR in H3 too), one pattern a venue in every panel.
HATCH = {"coinbase": "///", "kraken": "\\\\\\"}
# (title, the venues with a book of the pair on file over the window, stacked from the bottom)
USD = {"usdt": ("USDT/USD", ("coinbase", "kraken", "bitstamp", "cryptocom", "binanceus", "okx", "binance",
                             "bullish", "hashkey", "whitebit", "bybit", "bitget", "gateio", "bitso", "cexio")),
       "btc": ("BTC/USD", ("coinbase", "kraken", "bitstamp", "cryptocom", "binanceus", "bitfinex", "bullish",
                           "hashkey", "whitebit", "bitso", "cexio", "binance", "bybit", "gateio"))}
WP, DAILY, HOURLY = "wp", "daily", "hourly"
# (title, {venue: its book's source}), stacked from the bottom in that order
EUR = {"usdt": ("USDT/EUR", {"coinbase": WP, "kraken": WP, "bitstamp": WP, "binance": HOURLY, "bit2me": DAILY,
                             "whitebit": DAILY, "bitget": DAILY}),
       "btc": ("BTC/EUR", {"coinbase": WP, "kraken": WP, "bitstamp": WP, "bitvavo": WP, "binance": WP,
                           "bit2me": DAILY, "okx": DAILY, "whitebit": DAILY, "tothemoon": DAILY, "mexc": WP})}


def usd_shares(asset: str, venues: tuple[str, ...]) -> pd.DataFrame:
    monthly = volume.daily_venues(asset, "usd", venues, START, UNTIL).resample("MS").sum()
    return monthly.div(monthly.sum(axis=1), axis=0)


def eur_shares(asset: str, books: dict[str, str]) -> pd.DataFrame:
    venues = {source: tuple(v for v, s in books.items() if s == source) for source in (WP, DAILY, HOURLY)}
    parts = [volume.daily_wp_venues(asset, "eur", venues[WP], START, EUR_UNTIL)]
    parts += [volume.daily_venues(asset, "eur", venues[freq], START, EUR_UNTIL, freq=freq)
              for freq in (DAILY, HOURLY) if venues[freq]]
    monthly = pd.concat(parts, axis=1).fillna(0.0)[list(books)].resample("MS").sum()
    return monthly.div(monthly.sum(axis=1), axis=0)


# (pairs, their shares, the deck's books hatched): Coinbase's USDT/USD and its and Kraken's EUR books.
ROWS = ((USD, usd_shares, ("coinbase",)), (EUR, eur_shares, ("coinbase", "kraken")))


def main() -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharey=True)
    fig.patch.set_facecolor(SURF)
    frames, drawn = {}, {}
    for row, (pairs, shares, hatched) in zip(axes, ROWS):
        for ax, (asset, (title, books)) in zip(row, pairs.items()):
            frame = shares(asset, books)
            venues = list(frame.columns)
            stack(ax, frame, [COLOR[v] for v in venues], [NAMES[v] for v in venues],
                  {v: HATCH[v] for v in hatched})
            ax.set_title(title, color=INK, fontsize=11, loc="left")
            frames[title] = frame
            drawn.update(zip(*reversed(ax.get_legend_handles_labels())))
    for ax in axes.flat:
        ax.set_xlim(pd.Timestamp(START), pd.Timestamp(UNTIL) - pd.offsets.MonthBegin())
    order = [NAMES[v] for v in reversed(NAMES) if NAMES[v] in drawn]
    fig.legend([drawn[label] for label in order], order, frameon=False, fontsize=9, loc="center left",
               bbox_to_anchor=(1.0, 0.5))
    fig.tight_layout()
    name = "f_venue_share"
    print(figure.save(fig, name, group_of(__file__), dpi=150, facecolor=SURF, bbox_inches="tight"))
    plt.close(fig)
    long = pd.concat(frames, names=["pair", "month"]).stack().dropna().rename_axis(["pair", "month", "venue"])
    figure.save_numbers(long.rename("share").reset_index(), name, group_of(__file__))


if __name__ == "__main__":
    main()
