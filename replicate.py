"""Re-estimates the paper's tables that the gold panels carry and compares each with the paper's.

Downloads the gold panels (gold.zip on this repository's v1.1 release) into output/gold/ unless
they are there, writes the tables to output/tables/ with the paper's own code, then compares every
table with results/tables/ and exits 1 if any differs.

    python replicate.py
"""
import difflib
import hashlib
import json
import os
import pathlib
import shutil
import sys
import tempfile
import urllib.request
import zipfile

# One BLAS thread, as the paper's runs: a multithreaded sum can move a fit's last bits.
for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(var, "1")

import pandas as pd

from analysis.c3_border.close import t_dollar_share as share
from analysis.c3_border.close import t_target_legs_dollar_netside as netside_books
from analysis.c3_border.close import t_target_legs_dollar_netside_exchange as exchange
from analysis.c3_border.close import t_target_legs_dollar_regime as dollar
from analysis.c3_border.close import t_target_legs_kimchi_regime as kimchi
from analysis.c3_border.close import t_target_legs_level as level
from analysis.c3_border.flows import t_netside_premium_corr as netside
from core.render import tex
from core.stats import own_flows, pairwise

ROOT = pathlib.Path(__file__).resolve().parent
GOLD = ROOT / "output" / "gold"
GOLD_URL = ("https://github.com/lazybuttrying/dollar-stablecoin-arbitrage-replication/"
            "releases/download/v1.1/gold.zip")
GOLD_SHA256 = "cb061be04672cedf59c81a135c3680642d3365fe001856127a8dcdf4258ec01b"
PANELS = ("upbit_netbuy_daily", "upbit_kimchi_10min", "upbit_dollar_10min", "upbit_gross_10min",
          "upbit_netside_10min", "coinbase_netside_10min", "dollar_share_10min", "exchange_10min",
          "exchange_gross_10min")
CLOSE, FLOWS = "c3_border/close", "c3_border/flows"


def fetch_gold() -> None:
    if all((GOLD / f"{name}.parquet").exists() for name in PANELS):
        return
    print(f"Downloading the gold panels (299 MB) from {GOLD_URL}")
    with tempfile.TemporaryDirectory() as tmp:
        archive = pathlib.Path(tmp) / "gold.zip"
        with urllib.request.urlopen(GOLD_URL) as response, archive.open("wb") as out:
            shutil.copyfileobj(response, out)
        digest = hashlib.sha256(archive.read_bytes()).hexdigest()
        if digest != GOLD_SHA256:
            sys.exit(f"gold.zip's sha256 is {digest}, not {GOLD_SHA256}")
        with zipfile.ZipFile(archive) as z:
            z.extractall(GOLD.parent)


def gold(name: str) -> pd.DataFrame:
    return pd.read_parquet(GOLD / f"{name}.parquet")


def netside_corr(daily: pd.DataFrame) -> str:
    """t_netside_corr_slide: the runner's own steps, its two readers swapped for the panel's
    columns."""
    netside.daily = lambda coin: daily[coin.upper()].dropna()
    netside.premium_daily = lambda *args, **kwargs: daily[["K"]]
    (after, _), _ = pairwise.panels(netside.daily, netside.CRYPTOS, "D", netside.MIN_DAYS_PAIR,
                                    windows=(("Panel A", netside.AFTER),
                                             own_flows.WINDOWS[1]),
                                    percent=True)
    after = (after[0], pairwise.starred(after[1], netside.daily, netside.AFTER, "D",
                                        netside.STARRED))
    windows = netside.year_windows(netside.YEARS_FROM, own_flows.WINDOWS[0][1][1])
    years = pd.date_range(windows[0][0], windows[-1][1], freq="D")
    by_year = (r"Panel B. The kimchi premium with each crypto, year-long windows, "
               rf"{tex.period(years)} (\%)", netside.k_by_year(netside.CRYPTOS, windows))
    usdt = frozenset({"USDT"})
    tex.write_tabular([after, by_year], "t_netside_corr_slide", group=FLOWS, shade=usdt,
                      col_shade=usdt)
    return f"{FLOWS}/t_netside_corr_slide"


def exchange_tables(order: list[str]) -> list[str]:
    """t_target_legs_dollar_netside_exchange_slide on each exchange's frame, and its _inflow_slide
    on the same frame beside the exchange's USDT In and Out."""
    def split(long: pd.DataFrame) -> dict[str, pd.DataFrame]:
        return {book: long[long["book"] == book].drop(columns="book") for book in order}

    frames, gross = split(gold("exchange_10min")), split(gold("exchange_gross_10min"))
    heads = {book: ("", tex.bold_code(exchange.BOOKS[book].fiat),
                    f"({exchange.NAMES[exchange.BOOKS[book].venue]})") for book in frames}
    shade = frozenset({exchange.NIN[0], exchange.CROSS[0]})
    tex.write_tabular(tex.shade_significant([("", exchange.table(frames, heads))], shade),
                      "t_target_legs_dollar_netside_exchange_slide", group=CLOSE)
    tex.write_tabular(
        [tex.shade_significant(
            [(title, exchange.table({book: exchange.past_band(frame, side)
                                     for book, frame in gross.items()}, heads, flow, cross))],
            frozenset({flow[0], cross[0]}), sign)[0]
         for title, flow, cross, side, sign in exchange.GROSS],
        "t_target_legs_dollar_netside_exchange_inflow_slide", group=CLOSE, header_once=True)
    return [f"{CLOSE}/t_target_legs_dollar_netside_exchange_slide",
            f"{CLOSE}/t_target_legs_dollar_netside_exchange_inflow_slide"]


def books_table() -> str:
    """t_target_legs_dollar_netside_books_slide: its columns keep every bin or a sign of the
    lagged change, never an issuance window, so the runner's issuance reader returns nothing."""
    netside_books.after_issuance = lambda *args, **kwargs: None
    frames = {"upbit": gold("upbit_netside_10min"), "coinbase_usd": gold("coinbase_netside_10min")}
    titles = {"upbit": "Upbit USDT/KRW", "coinbase_usd": netside_books.panel("coinbase_usd")}
    tex.write_tabular(netside_books.panels_of(frames, titles, netside_books.SLIDE,
                                              netside_books.BOOK_COLUMNS, standardize=False),
                      "t_target_legs_dollar_netside_books_slide", group=CLOSE, header_once=True)
    return f"{CLOSE}/t_target_legs_dollar_netside_books_slide"


def dollar_share(long: pd.DataFrame, reference: dict) -> str:
    """t_dollar_share_slide: the panel already holds each currency's K and D in bp, so the
    runner's book reader returns them and its premia step passes them through."""
    share.books = lambda currency, *_: long[long["currency"] == currency][["K", "D"]]
    share.premia = lambda frame: frame
    venues = pd.DataFrame(reference["exchange_counts"]).T
    body = share.panel(share.COUNTRIES, pd.Series(reference["capital_control"]), venues)
    tex.write_tabular([("", body), ("", share.rank_row(body))], "t_dollar_share_slide",
                      group=CLOSE, header_once=True)
    return f"{CLOSE}/t_dollar_share_slide"


def write_tables(reference: dict) -> list[str]:
    k, d = gold("upbit_kimchi_10min"), gold("upbit_dollar_10min")
    kimchi.write((("", k, kimchi.LEGS, "-"),), "t_target_legs_kimchi_regime", CLOSE)
    dollar.write((("", d, dollar.LEGS, "-"),), "t_target_legs_dollar_regime_sd", CLOSE,
                 rows=((dollar.SD_ROW, f"{reference['usdt_sd']:.2f}"),))
    gross = gold("upbit_gross_10min")
    dollar.write(tuple((title, dollar.past_band(gross, side), legs, sign)
                       for title, legs, side, sign in dollar.GROSS),
                 "t_target_legs_dollar_regime_inflow", CLOSE)
    dollar.write(tuple((title, level.with_level(frame), legs, "-")
                       for (title, _, legs), frame in zip(level.PANELS, (k, d))),
                 "t_target_legs_level", CLOSE, extra=(level.LEVEL,))
    return [f"{CLOSE}/t_target_legs_kimchi_regime_slide",
            f"{CLOSE}/t_target_legs_dollar_regime_sd_slide",
            f"{CLOSE}/t_target_legs_dollar_regime_inflow_slide",
            f"{CLOSE}/t_target_legs_level_slide",
            books_table(),
            *exchange_tables(reference["exchange_order"]),
            dollar_share(gold("dollar_share_10min"), reference),
            netside_corr(gold("upbit_netbuy_daily"))]


def compare(names: list[str]) -> bool:
    same = True
    for name in names:
        built = (ROOT / "output" / "tables" / f"{name}.tex").read_text().splitlines()
        paper = (ROOT / "results" / "tables" / f"{name}.tex").read_text().splitlines()
        if built == paper:
            print(f"same     {name}")
            continue
        same = False
        print(f"DIFFERS  {name}")
        print("\n".join(difflib.unified_diff(paper, built, "paper", "rebuilt", lineterm="", n=0)))
    return same


if __name__ == "__main__":
    fetch_gold()
    reference = json.loads((ROOT / "data" / "reference.json").read_text())
    tables = write_tables(reference)
    print()
    sys.exit(0 if compare(tables) else 1)
