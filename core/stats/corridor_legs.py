"""Upbit's NOut of a crypto with Binance and Bybit alone, in BTC per bin, from Arkham's captures
(XRP's from the XRP Ledger's own payments): every transfer of $1,000 and up, each booked as
`flows_binned` books the lake's `ts_adj` (a withdrawal at its block, a deposit DEPOSIT_LAG after
Upbit's confirmations: BTC's at the confirming block's own timestamp, USDT's by its chain), at
Upbit's close of that minute over BTC/KRW's. Each KST day of the block is read from the narrowest
capture holding it, the windows cut at $100,000 left out, and a bin on a day any leg lacks is NaN."""
from __future__ import annotations

import pandas as pd

from core.io import corridors, flows_binned, onchain, rawdata
from core.io.rawdata import rawdata_root
from core.stats import hack_flows

DAY = pd.Timedelta(days=1)
THIN = "usd100000"


def _windows(asset: str, frm: str, to: str) -> list[tuple[pd.Timedelta, str, pd.Timestamp, pd.Timestamp]]:
    folder = rawdata_root() / corridors.FOLDER / f"asset={asset}" / f"from={frm}" / f"to={to}"
    found = []
    for path in folder.glob("window=*/data_0.parquet"):
        name = path.parent.name.removeprefix("window=")
        if not name.endswith(THIN):
            start, end = (pd.Timestamp(d) for d in name.split("_")[:2])
            found.append((end - start, name, start, end))
    return found


def _utc(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    return index.tz_localize("UTC") if index.tz is None else index


def _booked(asset: str, rows: pd.DataFrame, block: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Deposits in blocks at the UTC `block` booked as `flows_binned.transfers` books them."""
    ts = pd.Series(block.tz_convert(None))
    height = (rows["block_height"].reset_index(drop=True)
              if asset in flows_binned.CLOCKS and "block_height" in rows else None)
    chain = rows["chain"].reset_index(drop=True) if "chain" in rows else None
    at = flows_binned.booked(ts, flows_binned.confirmed(asset, ts, height, chain), pd.Series(True, index=ts.index))
    return pd.DatetimeIndex(at).tz_localize("UTC")


def _capture_leg(asset: str, out: bool, other: str, days: pd.DatetimeIndex) -> tuple[pd.Series, set]:
    frm, to = ("upbit", other) if out else (other, "upbit")
    windows = _windows(asset, frm, to)
    plan: dict[str, list[pd.Timestamp]] = {}
    for day in days:
        held = [w for w in windows if w[2] <= day <= w[3]]
        if held:
            plan.setdefault(min(held)[1], []).append(day)
    parts = []
    for name, held_days in plan.items():
        rows = corridors.capture_rows(asset, "upbit", out, name, other)
        block = _utc(pd.DatetimeIndex(corridors.block_time(asset, rows)))
        kept = ((corridors.amount(asset, rows, False).to_numpy() >= hack_flows.FLOOR_USD)
                & rawdata.day(block).isin(held_days))
        at = block if out else _booked(asset, rows, block)
        parts.append(pd.Series(corridors.amount(asset, rows, True).to_numpy()[kept], index=at[kept]))
    return pd.concat(parts).sort_index(), {d for ds in plan.values() for d in ds}


def _xrp_leg(out: bool, other: str, days: pd.DatetimeIndex) -> tuple[pd.Series, set]:
    fetched = onchain.months("upbit")
    months = sorted({d.to_period("M") for d in days if str(d.to_period("M")) in fetched})
    parts = []
    for month in months:
        start, end = (t.strftime("%Y%m%d") for t in (month.start_time, month.end_time))
        amounts = hack_flows.floored(
            lambda native: corridors.transfers_window("xrp", "upbit", out, start, end, other, native))
        parts.append(amounts.set_axis(_utc(amounts.index)))
    amounts = pd.concat(parts).sort_index()
    if not out:
        amounts = amounts.set_axis(amounts.index + hack_flows.deposit_lag("xrp"))
    return amounts, {d for d in days if d.to_period("M") in months}


def nout_by_exchange(crypto: str, index: pd.DatetimeIndex, step: str) -> pd.DataFrame:
    """Upbit's Out less In of `crypto` with each of Binance and Bybit, one column each, in BTC per
    `step` bin of the tz-naive UTC `index`."""
    width = pd.Timedelta(pd.tseries.frequencies.to_offset(step).nanos)
    lo, hi = index.min().tz_localize("UTC"), index.max().tz_localize("UTC") + width
    first, last = (rawdata.day(t) for t in (lo, hi - corridors.SECOND))
    days = pd.date_range(first, last, freq="D")
    covered, nets = set(days), {}
    for other in corridors.ABROAD:
        binned = {}
        for out in (True, False):
            amounts, have = (_xrp_leg(out, other, days) if crypto == "xrp"
                             else _capture_leg(crypto, out, other, days))
            covered &= have
            value = hack_flows.valued(amounts, crypto, "upbit", pd.Timedelta(0), lo, hi, "btc")
            value.index = value.index.tz_convert(None)
            binned[out] = value.groupby(value.index.floor(step)).sum()
        nets[other] = binned[True].sub(binned[False], fill_value=0.0).reindex(index, fill_value=0.0)
    day = rawdata.day(index.tz_localize("UTC"))
    return pd.DataFrame(nets).where(pd.Series(day.isin(covered), index=index), axis=0)


def nout(crypto: str, index: pd.DatetimeIndex, step: str) -> pd.Series:
    """Upbit's Out less In of `crypto` with Binance and Bybit in BTC per `step` bin of the tz-naive
    UTC `index`."""
    return nout_by_exchange(crypto, index, step).sum(axis=1, skipna=False)
