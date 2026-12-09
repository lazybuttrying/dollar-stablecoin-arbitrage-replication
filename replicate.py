"""Re-estimates the paper's tables that the gold panels carry and compares each with the paper's.

Downloads the gold panels (gold.zip on this repository's v1.4 release) into output/gold/ unless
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
from analysis.c3_border.close import t_target_legs_dollar_netside_groups as groups
from analysis.c3_border.close import t_target_legs_dollar_regime as dollar
from analysis.c3_border.close import t_target_legs_kimchi_regime as kimchi
from analysis.c3_border.close import t_target_legs_netbuy_exchange as netbuy
from analysis.c3_border.flows import t_netside_premium_corr as netside
from core.render import tex
from core.stats import own_flows, pairwise

ROOT = pathlib.Path(__file__).resolve().parent
GOLD = ROOT / "output" / "gold"
GOLD_URL = ("https://github.com/lazybuttrying/dollar-stablecoin-arbitrage-replication/"
            "releases/download/v1.4/gold.zip")
GOLD_SHA256 = "a34600959322f0b671ce482b64ffa7c1e7a61058eb7610c53bc267abf37a504f"
PANELS = ("upbit_netbuy_daily", "upbit_kimchi_10min", "upbit_dollar_10min", "upbit_gross_10min",
          "dollar_share_10min", "exchange_netbuy_10min", "exchange_10min", "exchange_gross_10min",
          "upbit_netside_10min", "coinbase_netside_10min")
CLOSE, FLOWS = "c3_border/close", "c3_border/flows"


def fetch_gold() -> None:
    if all((GOLD / f"{name}.parquet").exists() for name in PANELS):
        return
    print(f"Downloading the gold panels from {GOLD_URL}")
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


def by_book(long: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """A long panel's books, in the order the paper's code built them, each with its own columns: a
    column another book alone carries is all missing here and dropped."""
    return {book: long[long["book"] == book].drop(columns="book").dropna(axis=1, how="all")
            for book in pd.unique(long["book"])}


def netside_corr(daily: pd.DataFrame) -> str:
    """Table 2: the runner's own steps, its two readers swapped for the panel's columns."""
    netside.daily = lambda coin: daily[coin.upper()].dropna()
    netside.premium_daily = lambda *args, **kwargs: daily[["K"]]
    (after, _), _ = pairwise.panels(netside.daily, netside.CRYPTOS, "D", netside.MIN_DAYS_PAIR,
                                    windows=(("Panel A", netside.AFTER), own_flows.WINDOWS[1]),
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


def upbit_tables() -> list[str]:
    """Tables 4, 5 and A8: Upbit's designs as the panels hold them."""
    kimchi.write((("", gold("upbit_kimchi_10min"), kimchi.LEGS, "-"),), "t_target_legs_kimchi_regime",
                 CLOSE)
    dollar.write((("", gold("upbit_dollar_10min"), dollar.LEGS, "-"),), "t_target_legs_dollar_regime",
                 CLOSE)
    gross = gold("upbit_gross_10min")
    dollar.write(tuple((title, dollar.past_side(gross, side), legs, sign)
                       for title, legs, side, sign in dollar.GROSS),
                 "t_target_legs_dollar_regime_inflow", CLOSE)
    return [f"{CLOSE}/t_target_legs_kimchi_regime_slide", f"{CLOSE}/t_target_legs_dollar_regime_slide",
            f"{CLOSE}/t_target_legs_dollar_regime_inflow_slide"]


def share_and_netbuy(reference: dict) -> list[str]:
    """Tables 6 and 7. Table 6's Panel A from each currency's K, D and C in bp, its Panel B and Table 7
    from the exchanges' K frames, each NetBuy's raw value beside its leg; the capital-control
    scores from data/reference.json."""
    long = gold("dollar_share_10min")
    share.books = lambda currency, *_: long[long["currency"] == currency][["K", "D"]]
    share.premia = lambda frame: frame
    share.crypto = lambda currency, *_: long.loc[long["currency"] == currency, "C"]
    venues = pd.DataFrame(reference["exchange_counts"]).T
    body = share.panel(share.COUNTRIES, pd.Series(reference["capital_control"]), venues)
    paper = body.drop(columns=[share.VENUES_BTC, share.VENUES_USDT]).rename(
        columns={share.COLUMNS_USDT[0][0]: share.PAPER_USDT}, level=0)
    frames = by_book(gold("exchange_netbuy_10min"))
    netbuy.raw_net_buy = lambda book, crypto: frames[book][f"raw_NBuy_{crypto}"]
    tex.write_tabular([(share.PANEL_A, paper), (share.PANEL_B, netbuy.stats(frames))],
                      "t_dollar_share_slide", group=CLOSE, header_once=True)
    exchange.controls = lambda books, editions=None: {b: reference["control_by_book"][b] for b in books}
    fits = {book: frame.drop(columns=[c for c in frame if c.startswith("raw_")])
            for book, frame in frames.items()}
    netbuy.write(fits, netbuy.CRYPTOS, "t_target_legs_kimchi_netbuy_exchange")
    return [f"{CLOSE}/t_dollar_share_slide", f"{CLOSE}/t_target_legs_kimchi_netbuy_exchange_full_slide"]


def exchange_tables(reference: dict) -> list[str]:
    """Tables 9 and A10: the exchanges' frames, each year's capital-control groups from
    data/reference.json, and the gross panels in Table 6's order."""
    frames = by_book(gold("exchange_10min"))
    scores = {int(year): score for year, score in reference["control_by_year"].items()}
    pooled = groups.pools({book: frame for book, frame in frames.items()
                           if any(groups.column(book, score[book]) for score in scores.values())},
                          scores)
    tex.write_tabular(tex.shade_significant([("", groups.table(pooled))],
                                            frozenset({exchange.NIN[0], exchange.CROSS[0]})),
                      "t_target_legs_dollar_netside_groups_slide", group=CLOSE)
    gross = by_book(gold("exchange_gross_10min"))
    gross = {book: gross[book] for book in reference["exchange_order"]}
    heads = {book: ("", tex.bold_code(exchange.BOOKS[book].fiat),
                    f"({exchange.NAMES[exchange.BOOKS[book].venue]})") for book in gross}
    tex.write_tabular(
        [tex.shade_significant(
            [(title, exchange.table({book: exchange.past_side(f, side) for book, f in gross.items()},
                                    heads, flow, cross))],
            frozenset({flow[0], cross[0]}), sign)[0]
         for title, flow, cross, side, sign in exchange.GROSS],
        "t_target_legs_dollar_netside_exchange_inflow_slide", group=CLOSE, header_once=True)
    return [f"{CLOSE}/t_target_legs_dollar_netside_groups_slide",
            f"{CLOSE}/t_target_legs_dollar_netside_exchange_inflow_slide"]


def books_table() -> str:
    """Table A3: its columns keep every bin or a sign of the lagged change, never an issuance
    window, so the runner's issuance reader returns nothing."""
    netside_books.after_issuance = lambda *args, **kwargs: None
    frames = {"upbit": gold("upbit_netside_10min"), "coinbase_usd": gold("coinbase_netside_10min")}
    titles = {"upbit": "Upbit USDT/KRW", "coinbase_usd": netside_books.panel("coinbase_usd")}
    tex.write_tabular(netside_books.panels_of(frames, titles, netside_books.SLIDE,
                                              netside_books.BOOK_COLUMNS, standardize=False),
                      "t_target_legs_dollar_netside_books_slide", group=CLOSE, header_once=True)
    return f"{CLOSE}/t_target_legs_dollar_netside_books_slide"


def write_tables(reference: dict) -> list[str]:
    return [netside_corr(gold("upbit_netbuy_daily")), *upbit_tables(), *share_and_netbuy(reference),
            *exchange_tables(reference), books_table()]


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
