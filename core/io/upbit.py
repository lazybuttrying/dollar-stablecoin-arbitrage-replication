"""Upbit's NetSide and dRsv in BTC: each crypto's won over Upbit's own BTC/KRW of the same minute.

NetSide is each minute's taker buying less taker selling in won, over that minute's BTC/KRW;
SellerInit, taker selling alone, likewise.
Arkham's balances are a day apart, so a day's dRsv is priced at the day's mean minute ratio,
the crypto's KRW price over BTC's; XRP's ledger payments carry their own time, so each is priced
at its own minute's ratio. BTC's own NetSide and dRsv are already in BTC. dRsv in won is priced
the same way at the crypto's own KRW price, not through BTC. USDT's binned dRsv also comes in USDT
itself, for a fit on USDT alone.

Every transfer between Upbit and Bithumb from Upbit's USDT/KRW listing on, in the crypto's own
units, positive leaving Upbit (NOut = Out - In).

Arkham's own Upbit-Bithumb capture starts 2025-06-01, so the months before come from elsewhere:
USDT from the Tron n2n hourly flows (Ethereum's n2n holds no USDT between the two), BTC from
Upbit's own transactions (`onchain/btc/upbit_flows`) matched to every address Arkham's BTC legs
label Bithumb's. Over Arkham's window that match agrees with the capture day by day (corr 0.999
out, 0.998 in). XRP is the ledger's throughout."""
from __future__ import annotations

import functools

import duckdb
import numpy as np
import pandas as pd

from core.io import corridors, flows_binned, onchain, prices, rawdata
from core.io.onchain import crypto_net
from core.io.rawdata import KST, rawdata_root


def btc_krw_daily() -> pd.Series:
    """BTC/KRW's mean over each UTC day's minutes, to put a day's BTC back in won."""
    btc = corridors.btc_krw()
    return btc.groupby(btc.index.floor("D")).mean()


@functools.lru_cache(maxsize=16)
def reserve_net_won(crypto: str) -> pd.Series:
    """dRsv per UTC day, out less in, in won at the crypto's own KRW price."""
    return _priced(crypto, corridors.krw(crypto))


@functools.lru_cache(maxsize=8)
def reserve_net_btc_binned(crypto: str, freq: str = "h", domestic: bool = False,
                           chain: str | None = None, floored: bool = True) -> pd.Series:
    """dRsv per UTC `freq` bin, out less in, in BTC, tz-naive: each withdrawal and each deposit
    abroad (its share with another Korean venue left out, unless `domestic` keeps it) at its
    crypto's KRW price over BTC/KRW's of its own booked minute, BTC's own at its amount, a transfer
    under MIN_USD whole left out, the rest summed per minute, kept as `_floored` keeps NetSide's
    unless `floored` is off, then over the bin. A bin holding a transfer with no price yet is NaN.
    `chain` keeps one network's transfers (USDT's "tron" or "ethereum")."""
    return _binned(_valued(crypto, domestic, chain), crypto, freq, floored=floored).rename("dRsv")


@functools.lru_cache(maxsize=4)
def reserve_net_usdt_binned(freq: str = "h", domestic: bool = False,
                            floored: bool = True) -> pd.Series:
    """USDT's `reserve_net_btc_binned` in USDT itself, for a fit on USDT alone: the same transfers,
    floors and bins, each kept minute put back from BTC at its own ratio."""
    return _binned(_valued("usdt", domestic, None), "usdt", freq, corridors.ratio("usdt"),
                   floored).rename("dRsv")


@functools.lru_cache(maxsize=4)
def reserve_sides_usdt_binned(freq: str = "h", domestic: bool = False,
                              floored: bool = True) -> pd.DataFrame:
    """USDT's Out and In per bin in USDT itself, each side kept apart as `reserve_net_usdt_binned`
    keeps their net."""
    valued, ratio = _valued("usdt", domestic, None), corridors.ratio("usdt")
    return pd.DataFrame({"Out": _binned(valued.clip(lower=0.0), "usdt", freq, ratio, floored),
                         "In": -_binned(valued.clip(upper=0.0), "usdt", freq, ratio, floored)})


@functools.lru_cache(maxsize=4)
def reserve_net_usdt_moved(freq: str = "h", domestic: bool = False) -> pd.Series:
    """`reserve_net_usdt_binned` on the bins with a transfer alone, none filled with zero and no
    minute floored, for summary statistics."""
    return _moved(_valued("usdt", domestic, None), freq, corridors.ratio("usdt"),
                  floored=False).rename("dRsv")


@functools.lru_cache(maxsize=8)
def reserve_sides_btc_binned(crypto: str, freq: str = "h", domestic: bool = False,
                             floored: bool = True) -> pd.DataFrame:
    """Out and In per UTC `freq` bin in BTC, each side kept apart as `reserve_net_btc_binned` keeps
    their net."""
    valued = _valued(crypto, domestic, None)
    return pd.DataFrame({"Out": _binned(valued.clip(lower=0.0), crypto, freq, floored=floored),
                         "In": -_binned(valued.clip(upper=0.0), crypto, freq, floored=floored)})


def _valued(crypto: str, domestic: bool, chain: str | None) -> pd.Series:
    """Each transfer of MIN_USD or more, out less in, in BTC at its booked minute, indexed by that
    minute."""
    tx = flows_binned.transfers(crypto)
    if chain is not None:
        tx = tx[tx["chain"] == chain]
    tx = tx[~(corridors.transfer_dollars(crypto, tx["ts_adj"], tx["qty"]) < corridors.MIN_USD)]
    abroad = tx["qty"] if domestic else tx["qty"] * (1 - tx["domestic"])
    at = tx["ts_adj"].dt.floor("min").to_numpy()
    price = corridors.ratio(crypto).reindex(at).to_numpy()
    return pd.Series(abroad.to_numpy() * price, index=at)


def _moved(valued: pd.Series, freq: str, scale: pd.Series | None = None,
           floored: bool = True) -> pd.Series:
    """Per UTC `freq` bin with a transfer: each minute's net, kept as `_floored` keeps it unless
    `floored` is off, with `scale` divided by that minute's value of it, out of BTC, then summed; a
    bin holding a minute with no price NaN."""
    minute = valued.groupby(level=0).sum().mask(valued.isna().groupby(level=0).any())
    kept = _floored(minute) if floored else minute
    if scale is not None:
        kept = kept / scale.reindex(kept.index)
    return kept.groupby(kept.index.floor(freq)).sum().mask(
        kept.isna().groupby(kept.index.floor(freq)).any())


def _binned(valued: pd.Series, crypto: str, freq: str,
            scale: pd.Series | None = None, floored: bool = True) -> pd.Series:
    """`_moved` on every bin of the crypto's, a bin without a transfer a zero, for the fits."""
    return _moved(valued, freq, scale, floored).reindex(flows_binned.bins(crypto, freq), fill_value=0.0)


@functools.lru_cache(maxsize=8)
def net_side_binned(crypto: str, freq: str = "h", floored: bool = True) -> pd.Series:
    """NetSide per UTC `freq` bin with a trade, in BTC: each minute's won over that minute's
    BTC/KRW, kept as `_floored` keeps dRsv's unless `floored` is off, then summed over the bin. A
    bin whose minutes are all floored is a zero."""
    net = rawdata.minutely(crypto)["net"]
    btc = net / corridors.btc_krw().reindex(net.index)
    kept = _floored(btc) if floored else btc
    return (kept.groupby(kept.index.floor(freq)).sum()
            .reindex(net.index.floor(freq).unique(), fill_value=0.0).rename("NetSide"))


def volume_binned(crypto: str, freq: str = "D") -> pd.Series:
    """BuyerInit plus SellerInit per UTC `freq` bin with a trade, in BTC: each minute's won over
    that minute's BTC/KRW, as NetSide's, no minute floored."""
    minute = rawdata.minutely(crypto)
    btc = (minute["net"] + 2 * minute["sell"]) / corridors.btc_krw().reindex(minute.index)
    return btc.groupby(btc.index.floor(freq)).sum().rename("Volume")


def _floored(minute: pd.Series) -> pd.Series:
    """A minute's net flow in BTC, zero where its dollar value, at that minute's BTC/KRW and
    USD/KRW, is under MIN_USD; NaN stays NaN."""
    return minute.where(~(corridors.btc_dollars(minute) < corridors.MIN_USD), 0.0)


def _by_day(series: pd.Series) -> pd.Series:
    return series.groupby(series.index.floor("D")).sum()


@functools.lru_cache(maxsize=16)
def net_side(crypto: str, floored: bool = True) -> pd.Series:
    """NetSide per UTC day, in BTC, each minute kept as the binned legs keep it, or every minute
    with `floored` off."""
    out = net_side_binned(crypto, "D", floored)
    out.index = out.index.astype("datetime64[us]")
    return out


@functools.lru_cache(maxsize=16)
def seller_init(crypto: str) -> pd.Series:
    """Taker selling per UTC day, in BTC, priced as NetSide is."""
    if crypto == "btc":
        return rawdata.daily("btc")["sell"].rename("SellerInit")
    sell = rawdata.minutely(crypto)["sell"]
    return _by_day(sell / corridors.btc_krw().reindex(sell.index)).rename("SellerInit")


@functools.lru_cache(maxsize=16)
def reserve_net(crypto: str, domestic: bool = False) -> pd.Series:
    """dRsv per UTC day, out less in, in BTC: Upbit's own transfer records on the whole days they
    cover, kept as the binned legs are (each minute from $1,000, other Korean venues out unless
    `domestic` keeps them, deposits at their own block); Arkham's day balance, other Korean venues
    in, on the other days and for the cryptos with no records of their own (LINK, AVAX, TRX),
    where no transfer can be cut."""
    arkham = crypto_net("btc", "upbit") if crypto == "btc" else _priced(crypto, corridors.ratio(crypto))
    if crypto not in flows_binned.CONFIRMATIONS:
        return arkham
    own = reserve_net_btc_binned(crypto, "D", domestic).iloc[1:-1]
    own.index = own.index.astype("datetime64[us]")
    return pd.concat([arkham[~arkham.index.isin(own.index)], own]).sort_index().rename("dRsv")


def _priced(crypto: str, price: pd.Series) -> pd.Series:
    """The crypto's dRsv at `price` per minute: a day's net at the day's mean, each XRP payment
    at its own minute's."""
    price = price.dropna()
    if crypto != "xrp":
        return (crypto_net(crypto, "upbit") * price.groupby(price.index.floor("D")).mean()
                ).dropna().rename("dRsv")
    pay = onchain.payments("upbit")
    minute = pay["ts"].dt.tz_convert(None).dt.floor("min")
    signed = pay["xrp"].where(pay["dir"] == "out", -pay["xrp"]).to_numpy()
    priced = pd.Series(signed * price.reindex(minute).to_numpy(), index=minute.to_numpy())
    days = onchain.daily_net("upbit").index
    covered = days[(days >= price.index[0].floor("D")) & (days <= price.index[-1].floor("D"))]
    # A covered day with no payment is a zero, as in onchain.daily_net.
    return _by_day(priced.dropna()).reindex(covered, fill_value=0.0).rename("dRsv")


START = pd.Timestamp("2024-06-07", tz=KST)   # Upbit lists USDT/KRW
ARKHAM_FROM = pd.Timestamp("2025-06-01", tz=KST)
N2N = "onchain/stablecoin/tron_hourly_n2n_flow_cnt.parquet"
UPBIT_BTC = "onchain/btc/upbit_flows"


def nout(crypto: str) -> pd.Series:
    """Each transfer's amount, UTC-indexed, + Upbit -> Bithumb, - Bithumb -> Upbit."""
    if crypto == "btc":
        moved = _btc()
    elif crypto in ("usdt", "xrp"):
        moved = pd.concat([corridors.domestic(crypto, True, native=True),
                           -corridors.domestic(crypto, False, native=True)])
        if crypto == "usdt":
            moved = pd.concat([_n2n_usdt(), moved[moved.index >= ARKHAM_FROM]])
    else:
        raise ValueError(f"{crypto}: no Upbit-Bithumb flows before {ARKHAM_FROM:%Y-%m-%d}")
    return moved[moved.index >= START].sort_index()


def daily(crypto: str, scale: float, end: pd.Timestamp) -> pd.DataFrame:
    """Per KST day from `START` to `end` (exclusive): `prem`, the mean of Bithumb's one-minute
    close over Upbit's minus one in bp, and `nout` in the crypto's units over `scale`."""
    lo, hi = START.tz_convert("UTC"), end.tz_convert("UTC")
    grid = pd.date_range(lo, hi, freq="1min", inclusive="left")
    upbit, bithumb = (prices.minutes(crypto, "krw", v, lo, hi).reindex(grid).ffill(limit=10)
                      for v in ("upbit", "bithumb"))
    prem = ((bithumb / upbit - 1) * 1e4).tz_convert(KST).resample("D").mean()
    moved = nout(crypto)
    moved = moved[moved.index < hi].tz_convert(KST).resample("D").sum() / scale
    days = pd.date_range(START.normalize(), end.normalize(), freq="D", inclusive="left")
    return pd.DataFrame({"prem": prem.reindex(days), "nout": moved.reindex(days, fill_value=0.0)})


def _n2n_usdt() -> pd.Series:
    path = rawdata_root() / N2N
    rows = duckdb.sql(f"""
        select date, src, flow from '{path}' where token = 'tether'
          and ((src = 'upbit' and dst = 'bithumb') or (src = 'bithumb' and dst = 'upbit'))""").df()
    # The file's `date` is KST stamped as UTC.
    when = pd.DatetimeIndex(rows["date"]).tz_convert("UTC") - pd.Timedelta(hours=9)
    usdt = rows["flow"].to_numpy() / 1e6 * np.where(rows["src"] == "upbit", 1.0, -1.0)
    moved = pd.Series(usdt, index=when)
    return moved[moved.index < ARKHAM_FROM]


@functools.cache
def _btc() -> pd.Series:
    root, arkham = rawdata_root(), rawdata_root() / corridors.FOLDER / "asset=btc"
    con = duckdb.connect()
    con.sql(f"""create table bithumb as
        select distinct output_address addr
          from read_parquet('{arkham}/*/*/*/data_0.parquet', union_by_name = true)
         where output_entity = 'bithumb' or output_deposit_service = 'bithumb'
            or lower(output_label) like '%bithumb%'
        union
        select distinct trim(a) from (
          select unnest(string_split(from_addresses, ',')) a
            from read_parquet('{arkham}/from=bithumb/*/*/data_0.parquet', union_by_name = true))""")
    con.sql(f"create table upbit as select distinct address addr from '{root / UPBIT_BTC}/addresses.parquet'")
    # A transaction touching addresses in two batches is stored in both.
    con.sql(f"""create table tx as select distinct txid, block_height, side, n, address, sat
                from read_parquet('{root / UPBIT_BTC}/txs/*.parquet')""")
    legs = con.sql(f"""
        with ins as (
          select txid, max(block_height) height,
                 bool_or(address in (select addr from upbit)) from_upbit,
                 bool_or(address in (select addr from bithumb)) from_bithumb
            from tx where side = 'in' group by txid),
        outs as (
          select txid,
                 sum(case when address in (select addr from bithumb) then sat else 0 end) to_bithumb,
                 sum(case when address in (select addr from upbit) then sat else 0 end) to_upbit
            from tx where side = 'out' group by txid)
        select height, case when from_upbit then to_bithumb else -to_upbit end / 1e8 btc
          from ins join outs using (txid)
         where (from_upbit and not from_bithumb and to_bithumb > 0)
            or (from_bithumb and not from_upbit and to_upbit > 0)""").df()
    times = pd.read_parquet(root / corridors.HEADERS, columns=["height", "time_utc"]).set_index("height")["time_utc"]
    legs["time"] = legs["height"].map(times)
    legs = legs.dropna(subset=["time"])   # blocks past the header file's last
    return pd.Series(legs["btc"].to_numpy(), index=pd.DatetimeIndex(legs["time"]).tz_convert("UTC"))
