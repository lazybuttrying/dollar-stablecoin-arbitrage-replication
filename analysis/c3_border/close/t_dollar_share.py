"""H2: each currency's dollar premium D against its bitcoin premium K, their bins, means, medians and
SDs on 10-minute levels, beside the country's capital control (1 - Heritage Investment Freedom / 100, the
mean of CONTROL_EDITIONS) and the exchanges CoinGecko lists with a BTC/fiat and a USDT/fiat book (core.io.reference): each book's
last trade in the bin, bitcoin and USDT on one venue,
bitcoin from its minute candles or ticks, USDT from its fiat_books book, K's dollar leg Coinbase's
BTC/USD minutes, all over the rate at the bin's last minute so FX timing cannot split them; each
premium on the bins where its own books trade (K's bitcoin book and Coinbase's BTC/USD, D's USDT
book), from the third day after Upbit's USDT/KRW listing to Upbit's end; sorted by capital control,
then K's mean, both descending; HOME's dollar row with D alone, NO_USDT_BOOK's with K alone; the
crypto premium C on the right (`crypto`), on the bins where bitcoin's book, Binance's BTC/USDT and the
USDT book all trade; each premium's Spearman correlation of its mean with capital control, and its p,
printed for the text, which cites them (user, 2026-12-06: no table row).
f_dollar_corr reads `legs`, both premia on the bins where every book trades.

-> output/tables/c3_border/close/t_dollar_share_slide (the paper's, with Panel B, each exchange's
   NetBuy beside Table 8, `t_target_legs_netbuy_exchange.stats`),
   t_dollar_share_deck_slide (the deck's, no Panel B)
"""
from __future__ import annotations

import functools

import pandas as pd
from scipy.stats import spearmanr

from core.io import fiat, prices, rawdata
from core.io.rawdata import group_of
from core.io.reference import EURO, exchange_counts, mean_capital_control
from core.render import tex

BIN = "10min"
FIRST, LAST = pd.Timestamp("2024-06-10", tz="UTC"), pd.Timestamp("2026-09-01", tz="UTC")
GRAINS = ("1min",)
# The three latest Heritage editions (2023 to 2025 data), averaged.
CONTROL_EDITIONS = (2024, 2025, 2026)
# (currency, bitcoin's venue, its source: a candle grain or a tick book, USDT book, Heritage's
# country, row); EUR as the euro area's median member. CAD left out (user, 2026-11-17): its books
# trade on one exchange alone, Kraken, not a Canadian one. Bitso is the venue for Mexico and Brazil,
# Foxbit none (user, 2026-11-14); btc_brl left Bitso's book list when its Brazilian retail service
# ended (2026-10-30), but its trades still page.
SAME_VENUE = (
    ("KRW", "upbit", "1min", "upbit", "South Korea", "KRW (Upbit)"),
    ("TWD", "max", "1min", "max", "Taiwan", "TWD (MAX)"),
    ("TRY", "btcturk", "1min", "btcturk", "Turkey", "TRY (BtcTurk)"),
    ("EUR", "kraken", "EUR-BTC", "kraken_eur", EURO, "EUR (Kraken)"),
    ("GBP", "coinbase", "1min", "coinbase_gbp", "United Kingdom", "GBP (Coinbase)"),
    ("AUD", "btcmarkets", "1min", "btcmarkets_aud", "Australia", "AUD (BTC Markets)"),
    ("PHP", "coinsph", "1min", "coinsph_php", "Philippines", "PHP (Coins.ph)"),
    ("MXN", "bitso", "1min", "bitso_mxn", "Mexico", "MXN (Bitso)"),
    ("IDR", "indodax", "1min", "indodax_idr", "Indonesia", "IDR (Indodax)"),
    ("THB", "bitkub", "1min", "bitkub_thb", "Thailand", "THB (Bitkub)"),
    ("INR", "coindcx", "1min", "coindcx_inr", "India", "INR (CoinDCX)"),
    ("BRL", "bitso", "BRL-BTC", "bitso_brl", "Brazil", "BRL (Bitso)"),
)
# Japan's exchanges list no USDT book, and Kraken's USDT/JPY abroad trades 27 minutes a day, so JPY's
# row has K alone (user, 2026-11-17), from bitbank: bitFlyer keeps no public history. A book of None:
# no USDT book.
NO_USDT_BOOK = (("JPY", "bitbank", "1min", None, "Japan", "JPY (bitbank)"),)
# Coinbase's BTC/USD is every row's dollar leg, so the dollar's own row has no K: its D alone, from
# Coinbase's USDT/USD book with no FX. Kept out of SAME_VENUE, which f_dollar_corr reads.
HOME = ("USD", "coinbase", "1min", "coinbase_usd", "United States", "USD (Coinbase)")
# Table 4's rows, which Figure A2 and Table A5 draw too.
COUNTRIES = SAME_VENUE + NO_USDT_BOOK + (HOME,)
BTC, USDT = r"\mathit{Premium}_{BTC}", r"\mathit{Premium}_{USDT}"
CRYPTO = r"\mathit{Premium}^{\mathit{Crypto}}"
# (group, column): capital control ungrouped, then the exchange counts and each premium's bins, mean,
# median and SD under their names.
CONTROL = ("", "Capital control")
VENUES_BTC, VENUES_USDT = ("Exchanges, foreign/all", "BTC"), ("Exchanges, foreign/all", "USDT")
STATS = ("N", "Mean", "Median", "SD")
COLUMNS_BTC = tuple((f"${BTC}$, bp", stat) for stat in STATS)
COLUMNS_USDT = tuple((f"${USDT}$, bp", stat) for stat in STATS)
# The paper names USDT's premium as its text does and drops the exchange counts (user, 2026-12-06);
# the deck keeps both (user, 2026-11-11).
PAPER_USDT = r"$\PD$, bp"
# The crypto premium's level, on its own bins, beside the two (user, 2026-12-04): no N column.
COLUMNS_CRYPTO = tuple((f"${CRYPTO}$, bp", stat) for stat in STATS[1:])
MEAN_BTC, MEAN_USDT, MEAN_CRYPTO = COLUMNS_BTC[1], COLUMNS_USDT[1], COLUMNS_CRYPTO[0]
PANEL_A = "Panel A. Premia by fiat currency"
PANEL_B = r"Panel B. $\mathit{NetBuy}_{x,t-1}$ by exchange, denominated in BTC"


def binned(prints: pd.Series) -> pd.Series:
    """The last print in each 10-minute bin that has one."""
    return prints.groupby(prints.index.floor(BIN)).last()


@functools.cache
def usd() -> pd.Series:
    return binned(prices.minutes("btc", "usd", "coinbase", FIRST, LAST))


def bitcoin(currency: str, venue: str, source: str) -> pd.Series:
    if source in GRAINS:
        return prices.bars("btc", currency.lower(), venue, source, FIRST, LAST)
    return rawdata.last_prices(venue, source, FIRST, LAST)


@functools.cache
def offshore() -> pd.Series:
    return binned(prices.minutes("btc", "usdt", "binance", FIRST, LAST))


def crypto(currency: str, venue: str, source: str, book: str) -> pd.Series:
    """C in bp on the bins where bitcoin's book, Binance's BTC/USDT and the USDT book all trade:
    bitcoin's local price over Binance's BTC/USDT at the local USDT price."""
    frame = pd.concat([binned(bitcoin(currency, venue, source)), offshore(),
                       binned(fiat.usdt_minutes(book, FIRST, LAST))],
                      axis=1, keys=["local", "offshore", "stable"], sort=True).dropna()
    return (frame["local"] / (frame["offshore"] * frame["stable"]) - 1) * 1e4


def books(currency: str, venue: str, source: str | None, book: str | None) -> pd.DataFrame:
    """Each book's last print per bin, NaN where it did not trade; the dollar's rate is 1; bitcoin's
    all NaN with no `source`, USDT's with no `book`."""
    fx = (pd.Series(1.0, index=pd.date_range(FIRST, LAST, freq=BIN, inclusive="left"))
          if currency == "USD" else binned(prices.fx_minutes(FIRST, LAST, currency)))
    local = binned(bitcoin(currency, venue, source)) if source else pd.Series(dtype=float)
    stable = binned(fiat.usdt_minutes(book, FIRST, LAST)) if book else pd.Series(dtype=float)
    return pd.concat([local, fx, usd(), stable], axis=1, keys=["local", "fx", "usd", "stable"],
                     sort=True)


def premia(frame: pd.DataFrame) -> pd.DataFrame:
    """K and D in bp, each NaN where one of its books did not trade."""
    return pd.DataFrame({"K": (frame["local"] / frame["fx"] / frame["usd"] - 1) * 1e4,
                         "D": (frame["stable"] / frame["fx"] - 1) * 1e4})


def legs(currency: str, venue: str, source: str, book: str) -> pd.DataFrame:
    """K and D on the bins where every book trades."""
    return premia(books(currency, venue, source, book).dropna())


def stats(premium: pd.Series) -> tuple[str, ...]:
    traded = premium.dropna()
    if traded.empty:
        return ("--",) * len(STATS)
    return (f"{len(traded):,}", f"{traded.mean():.1f}", f"{traded.median():.1f}",
            f"{traded.std():.1f}")


def row(frame: pd.DataFrame, control: float, venues: pd.Series, c: pd.Series,
        home: bool = False) -> dict[tuple[str, str], str]:
    btc = ("--",) * len(STATS) if home else stats(frame["K"])
    return {CONTROL: f"{control:.2f}", VENUES_BTC: f"{venues['BTC foreign']}/{venues['BTC']}",
            VENUES_USDT: f"{venues['USDT foreign']}/{venues['USDT']}", **dict(zip(COLUMNS_BTC, btc)),
            **dict(zip(COLUMNS_USDT, stats(frame["D"]))), **dict(zip(COLUMNS_CRYPTO, stats(c)[1:]))}


def panel(countries: tuple, controls: pd.Series, venues: pd.DataFrame) -> pd.DataFrame:
    """A row per country; C where both bitcoin and USDT trade in the fiat, so not the dollar's or JPY's."""
    body = pd.DataFrame({tex.bold_code(label): row(premia(books(currency, venue, source, book)),
                                                   controls[country], venues.loc[currency],
                                                   crypto(currency, venue, source, book)
                                                   if book and currency != HOME[0] else pd.Series(dtype=float),
                                                   currency == HOME[0])
                         for currency, venue, source, book, country, label in countries}).T
    keys = pd.DataFrame({"control": body[CONTROL].astype(float),
                         "k": pd.to_numeric(body[MEAN_BTC], errors="coerce")})
    return body.loc[keys.sort_values(["control", "k"], ascending=False).index]


def rank_correlations(body: pd.DataFrame) -> dict[str, str]:
    control = body[CONTROL].astype(float)
    out = {}
    for mean in (MEAN_BTC, MEAN_USDT, MEAN_CRYPTO):
        values = pd.to_numeric(body[mean], errors="coerce").dropna()
        rho, p = spearmanr(control[values.index], values)
        out[mean[0]] = f"{rho:.2f} (p = {p:.3f})"
    return out


if __name__ == "__main__":
    # Imported here: Table 8's module imports this one, through t_target_legs_dollar_netside_exchange.
    from analysis.c3_border.close import t_target_legs_netbuy_exchange as netbuy

    venues = exchange_counts(tuple(currency for currency, *_ in COUNTRIES))
    body = panel(COUNTRIES, mean_capital_control(CONTROL_EDITIONS), venues)
    paper = body.drop(columns=[VENUES_BTC, VENUES_USDT]).rename(columns={COLUMNS_USDT[0][0]: PAPER_USDT},
                                                                  level=0)
    tex.write_tabular([(PANEL_A, paper), (PANEL_B, netbuy.stats(netbuy.frames()))],
                      "t_dollar_share_slide", group=group_of(__file__), header_once=True)
    tex.write_tabular([("", body)], "t_dollar_share_deck_slide", group=group_of(__file__))
    for premium, rank in rank_correlations(body).items():
        print(f"Rank correlation with control, {premium}: {rank}")
