"""Where v9 reads its data: one root, overridable; nothing else guesses.

Korea Standard Time against the UTC the data are stored in.

The silver tables fetcher builds in `rawdata/lake/` (fetcher `lake.*`): a DuckLake with a SQLite
catalog, attached read-only as `lake`, so a refresh writing it does not block a reader.

A tick book's last trade per UTC minute, from the lake's `trades_minutely` (fetcher `lake.trades`).

Upbit's published tick-level transactions, with the exchange's own aggressor flag:
no tick rule anywhere.

The ticks are `price/trades/upbit/book=<BOOK>/month=YYYY-MM/data_0.parquet`, a UTC month to a
file. Everything here but `multi_level` reads them per minute from the lake's `trades_minutely`
(fetcher `lake.trades`): taker buys and sells in the crypto and in won at each trade's own price,
and the minute's last price.

fetcher onchain.venue_usdt_deposits' months (Dagster's usdt_deposits_<chain>): a venue's USDT
deposit addresses on a chain and what reached them, each kind of file once a month."""
from __future__ import annotations

import functools
import os
import pathlib
import re

import duckdb
import pandas as pd
import pyarrow as pa


_HERE = pathlib.Path(__file__).resolve().parents[2]


def _home() -> pathlib.Path:
    """The folder that holds v9's main checkout beside `finalized/` and `rawdata/`.

    A git worktree can live anywhere, so its own parent says nothing; its `.git` file points
    at the main checkout's `.git`, whose parent is the checkout.
    """
    dotgit = _HERE / ".git"
    if not dotgit.is_file():
        return _HERE.parent
    gitdir = pathlib.Path(dotgit.read_text().split(":", 1)[1].strip())
    common = (gitdir / (gitdir / "commondir").read_text().strip()).resolve()
    return common.parent.parent


# The default is the current layout, not a promise about it: a tree that moves sets
# KP_RAWDATA rather than editing this file.
_DEFAULT_RAWDATA = _home() / "rawdata"


def rawdata_root() -> pathlib.Path:
    """The one `rawdata/` every input is read from: books, FX, reserves and Upbit's
    transactions."""
    root = pathlib.Path(os.environ.get("KP_RAWDATA", _DEFAULT_RAWDATA)).expanduser().resolve()
    if not root.is_dir():
        raise RuntimeError(f"{root} is not a directory. Set KP_RAWDATA to the rawdata/ that holds "
                           f"price/ and onchain/ (default: {_DEFAULT_RAWDATA}).")
    return root


def group_of(runner: str) -> str:
    """A runner's folder under `analysis/`, e.g. `c3_usdt_route/answer`:
    where its output goes."""
    analysis = _HERE / "analysis"
    return str(pathlib.Path(runner).resolve().parent.relative_to(analysis))


KST = "Asia/Seoul"


def utc(kst: str) -> pd.Timestamp:
    """A KST wall-clock string as a UTC timestamp."""
    return pd.Timestamp(kst, tz=KST).tz_convert("UTC")


def wall(stamps):
    """A UTC timestamp or index, or a frame or series on a UTC index, on KST wall time without a
    zone."""
    if isinstance(stamps, (pd.Timestamp, pd.DatetimeIndex)):
        return stamps.tz_convert(KST).tz_localize(None)
    return stamps.set_axis(stamps.index.tz_convert(KST).tz_localize(None))


def day(stamps):
    """The KST calendar day of a UTC timestamp or index, midnight and without a zone."""
    return wall(stamps).normalize()


@functools.cache
def _con() -> duckdb.DuckDBPyConnection:
    con = duckdb.connect()
    con.sql("SET TimeZone = 'UTC'")
    # A script starts with the bar on; Jupyter starts with it off and, without ipywidgets, refuses
    # any change to it.
    if con.sql("SELECT current_setting('enable_progress_bar')").fetchone()[0]:
        con.sql("SET enable_progress_bar = false")
    # Text leaves as large_string, the type pandas' str holds, so `frame` hands it over uncopied.
    con.sql("SET arrow_large_buffer_size = true")
    con.sql(f"ATTACH 'ducklake:sqlite:{rawdata_root() / 'lake' / 'catalog.sqlite'}' AS lake (READ_ONLY)")
    return con


def sql(query: str) -> duckdb.DuckDBPyRelation:
    return _con().sql(query)


def frame(query: str) -> pd.DataFrame:
    """`query`'s rows through Arrow: `.df()` builds every text value as a Python object first, several
    GB at peak over millions of transfers. A BIGINT comes back a nullable Int64, its NULLs kept."""
    con = _con()
    threads = con.sql("SELECT current_setting('threads')").fetchone()[0]
    # One thread: each of eight scanning threads leaves its own buffers resident, 2 GB more than the
    # frame over USDT's 12 million transfers, for some 8 seconds saved.
    con.sql("SET threads = 1")
    try:
        table = con.sql(query).fetch_arrow_table()
    finally:
        con.sql(f"SET threads = {threads}")
    return table.to_pandas(types_mapper={pa.int64(): pd.Int64Dtype()}.get)


# Venue and book names go into SQL literals.
VENUE = re.compile(r"[a-z0-9]+\Z")
TICK_BOOK = re.compile(r"[A-Z0-9]+-[A-Z0-9]+\Z")


def last_prices(venue: str, book: str, lo: pd.Timestamp, hi: pd.Timestamp) -> pd.Series:
    """The book's last trade in each minute with one in [lo, hi), UTC, in quote per base."""
    if not (VENUE.match(venue) and TICK_BOOK.match(book)):
        raise ValueError(f"no tick book can be named {venue}/{book}")
    frame = sql(f"""
        select minute, last_price from lake.trades_minutely
        where venue = '{venue}' and book = '{book}'
          and minute >= '{lo.isoformat()}' and minute < '{hi.isoformat()}' order by 1""").df()
    return pd.Series(frame["last_price"].to_numpy(), index=pd.DatetimeIndex(frame["minute"]).tz_convert("UTC"))


BOOK = re.compile(r"KRW-[A-Z0-9]+\Z")


def _folder(book: str):
    return rawdata_root() / "price" / "trades" / "upbit" / f"book={book}"


def _book(crypto: str) -> str:
    """The crypto's KRW book, raising FileNotFoundError as a missing folder of ticks did."""
    book = f"KRW-{crypto.upper()}"
    if not BOOK.match(book):
        raise ValueError(f"{crypto!r} names no book")
    if not sql(f"select 1 from lake.trades_minutely where book = '{book}' limit 1").fetchall():
        raise FileNotFoundError(f"no {book} transactions in the lake's trades_minutely")
    return book


@functools.lru_cache(maxsize=32)
def daily(crypto: str) -> pd.DataFrame:
    """Per UTC day: taker buy and sell in cryptos, turnover in won, NetSide = buy - sell."""
    frame = sql(f"""
        select cast(minute as date) d, sum(buy_qty) buy, sum(sell_qty) sell,
               sum(buy_quote + sell_quote) turnover
        from lake.trades_minutely where book = '{_book(crypto)}' group by 1 order by 1""").df()
    frame.index = pd.DatetimeIndex(frame.pop("d"))
    frame["NetSide"] = frame["buy"] - frame["sell"]
    return frame


@functools.lru_cache(maxsize=16)
def minutely(crypto: str) -> pd.DataFrame:
    """Per UTC minute with a trade, tz-naive: `net`, taker buy less taker sell in won, `sell`,
    taker sell in won, and `price`, the minute's last trade."""
    frame = sql(f"""
        select timezone('UTC', minute) m, buy_quote - sell_quote net, sell_quote sell,
               last_price price
        from lake.trades_minutely where book = '{_book(crypto)}' order by 1""").df()
    frame.index = pd.DatetimeIndex(frame.pop("m"))
    return frame


@functools.lru_cache(maxsize=64)
def won(crypto: str, freq: str) -> pd.DataFrame:
    """Per UTC `freq` bucket with a trade, in won, each trade at its own price: BuyerInit, SellerInit
    and NetSide, `minutely`'s taker buying, `sell` and `net` summed."""
    frame = minutely(crypto)[["net", "sell"]]
    bucket = frame.groupby(frame.index.floor(freq)).sum()
    return pd.DataFrame({"BuyerInit": bucket["net"] + bucket["sell"], "SellerInit": bucket["sell"],
                         "NetSide": bucket["net"]})


def binned(crypto: str, lo: pd.Timestamp, hi: pd.Timestamp, every: str) -> pd.DataFrame:
    """Per `every` bucket in [lo, hi), UTC: `NetTurnover`, taker buy less taker sell, and
    `Turnover`, both in won, and `buy` and `sell`, taker buy and sell in cryptos, as `daily`.
    `lo`, `hi` and `every` fall on whole minutes, the grain the lake keeps."""
    start, end = lo.tz_convert(None), hi.tz_convert(None)
    if start != start.floor("min") or end != end.floor("min") or pd.Timedelta(every) % pd.Timedelta("1min"):
        raise ValueError(f"[{lo}, {hi}) by {every} splits a minute; the lake holds whole minutes")
    minutes = int(pd.Timedelta(every) / pd.Timedelta("1min"))
    frame = sql(f"""
        select time_bucket(interval '{minutes} minutes', timezone('UTC', minute)) b,
               sum(buy_quote - sell_quote) NetTurnover, sum(buy_quote + sell_quote) Turnover,
               sum(buy_qty) buy, sum(sell_qty) sell
        from lake.trades_minutely
        where book = '{_book(crypto)}' and timezone('UTC', minute) >= '{start}'
              and timezone('UTC', minute) < '{end}'
        group by 1 order by 1""").df()
    frame.index = pd.DatetimeIndex(frame.pop("b")).tz_localize("UTC")
    return frame


def multi_level(crypto: str, months: pd.PeriodIndex, min_depth_bp: float) -> pd.DataFrame:
    """One taker order filling two or more prices: the trades one side prints in one millisecond,
    their prices monotone in seq. Rows `ts` (UTC, tz-naive), `side` and `depth`, |last price /
    first price - 1| in bp, at least `min_depth_bp`, in time order."""
    folder = _folder(f"KRW-{crypto.upper()}")
    # Before 2024-10 the trades within one millisecond are not in seq order of execution, so the
    # monotone filter drops most groups there; callers start in 2024-11. One month a query: the
    # window over every month at once runs out of memory.
    parts = [duckdb.sql(f"""
        with t as (select timestamp ts, side, seq, price,
                          price - lag(price) over (partition by timestamp, side order by seq) dp
                   from read_parquet('{folder}/month={m}/data_0.parquet')),
             g as (select ts, side, count(distinct price) levels,
                          sum(case when (side = 'buy' and dp < 0) or (side = 'sell' and dp > 0)
                                   then 1 else 0 end) reversals,
                          arg_min(price, seq) first_price, arg_max(price, seq) last_price
                   from t group by 1, 2)
        select timezone('UTC', ts) ts, side, abs(last_price / first_price - 1) * 1e4 depth
        from g where levels >= 2 and reversals = 0
                 and abs(last_price / first_price - 1) * 1e4 >= {min_depth_bp}""").df()
             for m in months.astype(str)]
    frame = pd.concat(parts).sort_values("ts").reset_index(drop=True)
    frame["ts"] = pd.DatetimeIndex(frame["ts"])
    return frame


# A venue's own USDT wallets on one chain (fetcher's usdt_flows); its `seeds.csv` sits at `venue=<venue>/`.
USDT_FLOWS = "onchain/flows/target=usdt"
FLOWS = USDT_FLOWS + "/venue={venue}/chain={chain}"
DEPOSITS = "onchain/deposits/target={target}/currency=*/venue={venue}/chain={chain}/year=*/month=*/{name}.parquet"
# The months of deposit pulls the panels span (Dagster's usdt_deposits_<chain> partitions).
SAMPLE = pd.period_range("2024-06", "2026-08", freq="M")
# A pull reaches back up to 35 days before a sweep (fetcher's LOOKBACK), so a month swept that long
# after SAMPLE still holds arrivals from inside it. Months after READ hold none; reading them would let
# a later pull reclassify deposit addresses (`reaching`) and move SAMPLE's NetIn.
READ = pd.period_range(SAMPLE[0], (SAMPLE[-1].end_time + pd.Timedelta(days=35)).to_period("M"), freq="M")


def _month(path: pathlib.Path) -> pd.Period:
    return pd.Period(f"{path.parent.parent.name[5:]}-{path.parent.name[6:]}", "M")


def months(venue: str, chain: str, name: str, columns: list[str] | None = None,
           target: str = "usdt") -> pd.DataFrame | None:
    """The venue's `name` file of every READ month pulled on the chain, stacked; None if none was."""
    files = sorted(f for f in rawdata_root().glob(DEPOSITS.format(target=target, venue=venue, chain=chain, name=name))
                   if _month(f) in READ)
    if not files:
        return None
    return pd.concat([pd.read_parquet(f, columns=columns) for f in files], ignore_index=True)


def pulled(venue: str, chain: str, target: str = "usdt") -> set[pd.Period]:
    """The months whose deposits the venue has on file on the chain."""
    files = rawdata_root().glob(DEPOSITS.format(target=target, venue=venue, chain=chain, name="deposits"))
    return {_month(f) for f in files}


def reaching(found: pd.DataFrame, target: str = "usdt") -> pd.Series:
    """Each address's share of what it sent that reached the venue's wallets, its months weighted by
    what it sent in each."""
    out = found[f"out_{target}"]
    sent = out.groupby(found["address"]).sum()
    return ((found["to_wallets"] * out).groupby(found["address"]).sum() / sent).fillna(0.0)
