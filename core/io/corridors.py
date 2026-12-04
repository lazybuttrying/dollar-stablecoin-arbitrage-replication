"""The corridors abroad: each transfer between a Korean venue and Binance or Bybit, with its
time and dollar value, one series per asset, direction, counterparty and window.

BTC, DOGE, ETH, SOL, USDT, TRX and the other Solana-network tokens Upbit lost in 2025 (notice
5800, 2025-11/12 only) are Arkham's web captures, one leg per
`asset=<a>/from=<venue>/to=<venue>/window=<YYYYMMDD_YYYYMMDD>/`: its flat `data_0.parquet`, every
transfer from $1 (the page's own `rows.json` is folded into `rows_archive.tar.zst`).
BTC's and DOGE's are one row per output
(`is_<counterparty>` keeps the leg's own, `output_usd` the amount); the others' one row per
transfer (`usd`). A capture that
Arkham answered with no rows reads as empty; a capture never made raises. XRP is the XRP Ledger's own record (Arkham does not index it): each payment whose
counterparty is that venue's wallets, valued at Binance's XRP/USDT close of its hour.

Between Upbit and Bithumb (`domestic`) a UTXO output is flagged by the venue it lands at.
Some legs with the venues abroad hold only transfers from a floor, their window ending `_usd<N>`
(USDT and TRX with Binance, Bybit and OKX outside the hack windows).

Won prices on BTC/KRW's minutes, and a transfer's dollar value at them."""
from __future__ import annotations

import functools

import numpy as np
import pandas as pd

from core.io import onchain, prices, rawdata
from core.io.rawdata import rawdata_root


FOLDER = "onchain/transfers/arkham"
# OKX is captured but left out: from 2025-04 its USDT flows into Upbit, against the corridor's
# direction, and it carries a tenth of the USDT Upbit moves abroad.
ABROAD = ("binance", "bybit")
UTXO = ("btc", "doge")   # one row per output; the others one row per transfer
WINDOWS = {2019: ("20191101", "20191231"), 2025: ("20251101", "20251231")}   # Upbit's own hacks
BITHUMB_2019_WINDOW = ("20190301", "20190430")
BITHUMB_2026_WINDOW = ("20260101", "20260228")
DOMESTIC_WINDOW = "20250601_20260928"   # Upbit and Bithumb
SEEN = "onchain/btc/mempool/{venue}_tx_seen.parquet"   # ../fetcher onchain.btc_mempool
HEADERS = "onchain/btc/btc_block_headers.parquet"    # ../fetcher onchain.btc_blocks
SECOND = pd.Timedelta("1s")
PAD = pd.Timedelta(hours=6)   # a BTC transfer's block can trail its departure, and its credit its block


def leaf(asset: str, frm: str, to: str, window: str):
    """One capture leg's folder, `window` as `YYYYMMDD_YYYYMMDD` (KST, inclusive)."""
    return (rawdata_root() / FOLDER / f"asset={asset}" / f"from={frm}" / f"to={to}"
            / f"window={window}")


def _xrp(venue: str, out: bool, start: str, end: str, other: str, native: bool) -> pd.Series:
    first, last = pd.Timestamp(start, tz="UTC"), pd.Timestamp(end, tz="UTC")
    if not {str(m) for m in pd.period_range(first, last, freq="M")} <= onchain.months(venue):
        raise FileNotFoundError(f"xrp/{venue}/{start}-{end}: payments not fetched")
    frame = onchain.payments(venue)
    frame = frame[(frame["cp_name"] == other) & (frame["dir"] == ("out" if out else "in"))
                  & (frame["ts"] >= first) & (frame["ts"] < last + pd.Timedelta(days=1))]
    price = 1.0 if native else prices.hourly("xrp", "usdt", "binance").reindex(
        frame["ts"].dt.floor("h")).to_numpy()
    return pd.Series(frame["xrp"].to_numpy() * price,
                     index=pd.DatetimeIndex(frame["ts"])).sort_index()


@functools.cache
def transfers_window(asset: str, venue: str, out: bool, start: str, end: str,
                     other: str = "binance", native: bool = False,
                     departed: bool = False) -> pd.Series:
    """Dollar value of each transfer between `venue` and `other`, or with `native` its amount in
    the asset's own units, indexed by its UTC time, over an explicit capture window (`start`/`end`
    as Arkham's capture stems spell them, `YYYYMMDD`). The time is its block's, or with `departed`
    its first sighting in BTC's mempool; every other chain settles within its block's seconds."""
    if asset == "xrp":
        return _xrp(venue, out, start, end, other, native)
    return capture(asset, venue, out, f"{start}_{end}", other, native, departed)


def capture(asset: str, venue: str, out: bool, window: str, other: str, native: bool,
             departed: bool = False) -> pd.Series:
    frm, to = (venue, other) if out else (other, venue)
    return _leg(asset, frm, to, window, other, native, departed)


def capture_rows(asset: str, venue: str, out: bool, window: str, other: str) -> pd.DataFrame:
    """`capture`'s rows as captured, its block heights and chains beside its amounts."""
    frm, to = (venue, other) if out else (other, venue)
    return _frame(asset, frm, to, window, other)


@functools.cache
def _sighted(venue: str) -> pd.Series:
    """When BTC's mempool first saw each transfer between `venue` and the venues abroad."""
    seen = pd.read_parquet(rawdata_root() / SEEN.format(venue=venue), columns=["txid", "first_seen_utc"])
    return seen.set_index("txid")["first_seen_utc"]


def _frame(asset: str, frm: str, to: str, window: str, flagged: str) -> pd.DataFrame:
    """One capture leg's rows; a UTXO asset keeps the outputs Arkham flags as `flagged`'s."""
    path = leaf(asset, frm, to, window) / "data_0.parquet"
    if not path.is_file():
        raise FileNotFoundError(f"{asset} {frm}->{to} {window}: not captured")
    frame = pd.read_parquet(path)
    return frame[frame[f"is_{flagged}"]] if asset in UTXO else frame


def block_time(asset: str, rows: pd.DataFrame) -> pd.Series:
    return rows["block_time_utc"] if asset in UTXO else rows["time"]


def amount(asset: str, rows: pd.DataFrame, native: bool) -> pd.Series:
    if asset in UTXO:
        return rows["output_btc" if native else "output_usd"].astype("float64")
    return rows["unit_value" if native else "usd"].astype("float64")


def _leg(asset: str, frm: str, to: str, window: str, flagged: str, native: bool,
         departed: bool = False) -> pd.Series:
    """One capture leg; a UTXO asset keeps the outputs Arkham flags as `flagged`'s."""
    frame = _frame(asset, frm, to, window, flagged)
    when = block_time(asset, frame)
    if departed and asset in UTXO:
        if asset != "btc":
            raise ValueError(f"{asset}: no mempool sightings")
        when = frame["txid"].map(_sighted(to if frm == flagged else frm))
        assert when.notna().all(), f"{asset} {frm}->{to}: a transfer the mempool never saw"
    return pd.Series(amount(asset, frame, native).to_numpy(), dtype="float64",
                     index=pd.DatetimeIndex(when)).sort_index()


@functools.cache
def transfers(asset: str, venue: str, out: bool, year: int, other: str = "binance",
              native: bool = False, departed: bool = False) -> pd.Series:
    """`transfers_window` in the window captured around Upbit's `year` hack (t_corridor)."""
    return transfers_window(asset, venue, out, *WINDOWS[year], other=other, native=native,
                            departed=departed)


@functools.cache
def abroad(asset: str, venue: str, out: bool, year: int,
           others: tuple[str, ...] = ABROAD, native: bool = False,
           departed: bool = False) -> pd.Series:
    """Every transfer between `venue` and the venues abroad in `others` (by default both,
    Binance and Bybit)."""
    return pd.concat([transfers(asset, venue, out, year, other, native, departed)
                      for other in others]).sort_index()


def covering(asset: str, frm: str, to: str, lo: pd.Timestamp, hi: pd.Timestamp) -> str:
    """The narrowest captured window of one leg whose KST days hold [lo, hi)."""
    first, last = (rawdata.day(t) for t in (lo, hi - SECOND))
    held = []
    for path in (rawdata_root() / FOLDER / f"asset={asset}" / f"from={frm}" / f"to={to}").glob(
            "window=*/data_0.parquet"):
        window = path.parent.name.removeprefix("window=")
        start, end = (pd.Timestamp(d) for d in window.split("_")[:2])
        if start <= first and last <= end:
            held.append((end - start, window))
    if not held:
        raise FileNotFoundError(f"{asset} {frm}->{to}: no capture holds {lo} to {hi}")
    return min(held)[1]


@functools.cache
def btc_transfers(venue: str, out: bool, lo: pd.Timestamp, hi: pd.Timestamp,
                  others: tuple[str, ...] = ABROAD) -> pd.DataFrame:
    """Every BTC transaction between `venue` and the venues abroad whose block falls within PAD of
    [lo, hi), one row a txid: its first sighting in the mempool (`departed`), its block's height,
    and the BTC and dollars of the outputs that are the leg's own, summed over the transaction.
    Each leg is read from the narrowest capture holding [lo, hi)."""
    lo_, hi_ = lo - PAD, hi + PAD
    legs = []
    for o in others:
        frm, to = (venue, o) if out else (o, venue)
        rows = _frame("btc", frm, to, covering("btc", frm, to, lo, hi), o)
        legs.append(rows[(rows["block_time_utc"] >= lo_) & (rows["block_time_utc"] < hi_)])
    tx = pd.concat(legs).groupby("txid").agg(height=("block_height", "first"),
                                             btc=("output_btc", "sum"), usd=("output_usd", "sum"))
    tx["departed"] = tx.index.map(_sighted(venue))
    assert tx["departed"].notna().all(), "a BTC transfer the mempool never saw"
    return tx.sort_values("departed")


def within(asset: str, venue: str, out: bool, lo: pd.Timestamp, hi: pd.Timestamp,
           others: tuple[str, ...] = ABROAD, native: bool = False) -> pd.Series:
    """Every transfer in [lo, hi) between `venue` and the venues in `others`, each leg read from
    the narrowest capture holding the span."""
    legs = []
    for o in others:
        frm, to = (venue, o) if out else (o, venue)
        legs.append(_leg(asset, frm, to, covering(asset, frm, to, lo, hi), o, native))
    s = pd.concat(legs).sort_index()
    return s[(s.index >= lo) & (s.index < hi)]


@functools.cache
def _block_times() -> pd.Series:
    """Each Bitcoin block's own timestamp, by height."""
    headers = pd.read_parquet(rawdata_root() / HEADERS, columns=["height", "time_utc"])
    return headers.set_index("height")["time_utc"]


def confirmed(heights: pd.Series, confirmations: int) -> pd.Series:
    """When a transaction in each block at `heights` reaches `confirmations`: the timestamp of the
    block `confirmations - 1` above its own."""
    times = _block_times().reindex(heights.to_numpy() + confirmations - 1)
    assert times.notna().all(), "a block above the transfer is not on file"
    return times.set_axis(heights.index)


@functools.cache
def domestic(asset: str, out: bool, native: bool = False) -> pd.Series:
    """Every transfer from Upbit to Bithumb (`out`) or back that is on file: Arkham's legs from
    $1, XRP's ledger payments every one, valued at Binance's XRP/USDT close of its hour."""
    if asset == "xrp":
        p = onchain.payments("upbit")
        p = p[(p["cp_name"] == "bithumb") & (p["dir"] == ("out" if out else "in"))]
        amount = pd.Series(p["xrp"].to_numpy(), index=pd.DatetimeIndex(p["ts"])).sort_index()
        if native:
            return amount
        price = prices.hourly("xrp", "usdt", "binance").reindex(amount.index.floor("h"),
                                                                method="ffill")
        return amount * price.to_numpy()
    frm, to = ("upbit", "bithumb") if out else ("bithumb", "upbit")
    return _leg(asset, frm, to, DOMESTIC_WINDOW, to, native)


# A transfer under this, in dollars, is left out of dRsv, whichever crypto it moves; a minute's net
# flow under it counts as zero, in dRsv and NetSide alike, as the Arkham captures behind the
# corridor tables.
MIN_USD = 1_000


@functools.cache
def btc_krw() -> pd.Series:
    """BTC/KRW every minute, the last trade carried across a minute with none."""
    price = rawdata.minutely("btc")["price"]
    return price.reindex(pd.date_range(price.index[0], price.index[-1], freq="min")).ffill()


@functools.cache
def usd_krw() -> pd.Series:
    """USD/KRW every minute of BTC/KRW's, the last print carried across a minute with none, the
    lake's stray quotes dropped."""
    prints = prices.fx_prints().tz_convert(None)
    grid = btc_krw().index
    return prints.reindex(prints.index.union(grid)).ffill().reindex(grid)


@functools.lru_cache(maxsize=16)
def krw(crypto: str) -> pd.Series:
    """The crypto's KRW price every minute from its own first trade, on BTC/KRW's minutes."""
    btc = btc_krw()
    return btc if crypto == "btc" else rawdata.minutely(crypto)["price"].reindex(btc.index).ffill()


@functools.lru_cache(maxsize=16)
def ratio(crypto: str) -> pd.Series:
    """The crypto's KRW price over BTC's, every minute from its own first trade."""
    return (krw(crypto) / btc_krw()).dropna()


def btc_dollars(btc: pd.Series) -> np.ndarray:
    """The BTC amounts' absolute dollar value, each at its own minute's BTC/KRW and USD/KRW."""
    at = btc.index
    return btc.abs().to_numpy() * btc_krw().reindex(at).to_numpy() / usd_krw().reindex(at).to_numpy()


def transfer_dollars(crypto: str, ts: pd.Series, qty: pd.Series) -> np.ndarray:
    """Each transfer's absolute dollar value at its own minute; NaN where the crypto has no price yet."""
    at = pd.DatetimeIndex(ts).floor("min")
    return btc_dollars(pd.Series(qty.to_numpy() * ratio(crypto).reindex(at).to_numpy(), index=at))
