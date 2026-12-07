"""A venue abroad's BTC with Binance and Bybit, or with every wallet but its own, per bin, from
WalletExplorer's common-input clusters (rawdata/onchain/flows/target=btc, its README names each
cluster and how it was found): a transfer into one of the venue's clusters from such a wallet less one
out to it, in BTC. A withdrawal counts at its block, a deposit when the venue's CONFIRMATIONS are on top of it, as
`flows_binned` books Upbit's. A transfer under MIN_USD at Binance's BTC/USDT close of its minute is
left out, as `venue_usdt` leaves out a USDT one.

A venue's USDT out less in with exchanges alone, per bin in BTC: the transfers whose other side is an
address the corridor labels name as an exchange's (hot wallets and deposit addresses), the venue's own
entity, Tether and the Tether Treasury's addresses left out. The other `venue_usdt` rules stand: the
venues' edges from fetcher's venue_usdt_flows, each minute put in BTC at Binance's BTC/USDT close,
a transfer or a minute's net under MIN_USD a zero. Upbit's Tron side is its wallets' transfers
(`venue=upbit/chain=tron/transfers`), its Ethereum side `venue=upbit/chain=ethereum/edges`.

A venue's USDT reserve at the start of each bin, in USDT: Arkham's hot + cold level at that UTC
midnight (`onchain._reserve_balance`) plus the venue's own wallets' net inflow since, Tether Treasury's
transfers included, each at its block. Offered only where the wallets' daily net reproduces Arkham's
daily change, 2024-06-10..2026-09-30, on the chains `venue_usdt` reads: Upbit corr 0.9999, BTC
Markets and Bitso 1.000, BtcTurk 0.999, VALR 0.988 with its Solana wallet (the rest is Tron deposit
addresses Arkham counts). Left out where Arkham counts fewer wallets than the flows read, so the
intraday path would not close on the next midnight: MAX (0.68, 2 of its 12 Tron wallets), Coins.ph
(0.75) and HashKey (0.74, none of its Tron wallets) since their wallet lists of 2026-11-08/09."""
from __future__ import annotations

import functools

import pandas as pd

from core.io import flows_binned, flows_binned as FB, onchain, prices, rawdata, venue_usdt
from core.io.corridors import MIN_USD
from core.io.rawdata import rawdata_root


FOLDER = "onchain/flows/target=btc"
COUNTERPARTIES = ("Binance", "Bybit")
# Each venue's BTC deposit confirmations, read 2026-11-09 and counted as blocks on top of the
# deposit's own, as Upbit's are: Bitso's fee pages "3 Confirmaciones" (its help centre still says 4),
# BtcTurk's help desk "1 madenci onayı" (edited 2026-07-14), MAX's public /api/v3/currencies
# `deposit_confirmations`. None states its own processing time after them, so none is added. Read
# 2026-12-05: Kraken's "Cryptocurrency deposit processing times" (support.kraken.com, dated 2026-10-22)
# "Bitcoin (BTC) | 3 Confirmations"; Foxbit's help centre "duas confirmações" (edited 2025-03-28) and its
# /rest/v3/currencies `min_to_confirm` "2"; Bitkub's official API docs (rest-v4.md) BTC `min_confirm` 3,
# as its Thai help page, though an English one says 6. Read 2026-12-07: CoinDCX's public
# api.coindcx.com/api/v1/currencies BTC `confirmations` 2; VALR's help article 360029561452 "Bitcoin (BTC) -
# 2 confirmations" in every copy to Wayback 20220928132751 (no count printed since 20221210031313), its last
# published count, as its ether's 15 in venue_usdt. Indodax prints none outside the logged-in deposit
# screen, so its clusters stay unread.
CONFIRMATIONS = {"bitso": 3, "btcturk": 1, "max": 3, "kraken": 3, "foxbit": 2, "bitkub": 3, "coindcx": 2,
                 "valr": 2}


def _venue(venue: str):
    return rawdata_root() / FOLDER / f"venue={venue}"


@functools.cache
def _peers(entities: tuple[str, ...]) -> frozenset[str]:
    """The clusters of `entities` among the counterparties every venue trades with."""
    frame = pd.read_csv(rawdata_root() / FOLDER / "counterparties.csv", dtype=str)
    return frozenset(frame.loc[frame["entity"].isin(entities), "cluster"])


@functools.cache
def _own(venue: str) -> frozenset[str]:
    return frozenset(pd.read_csv(_venue(venue) / "clusters.csv", dtype=str)["cluster"])


@functools.lru_cache(maxsize=2)
def _txs(venue: str) -> pd.DataFrame:
    return pd.read_parquet(_venue(venue) / "chain=bitcoin" / "txs.parquet",
                           columns=["time", "type", "counterparty", "btc"])


@functools.cache
def _height_at() -> pd.Series:
    """Each block's height by its own timestamp; WalletExplorer stamps a transaction with its block's."""
    clock = flows_binned._clock("btc")
    height = pd.Series(clock.index, index=clock.to_numpy())
    return height[~height.index.duplicated()]


def _credited(times: pd.Series, n: int) -> pd.Series:
    """When `n` blocks are on top of the blocks stamped `times`, never before them; the average block
    time where the clock has no such block (after its last day)."""
    clock = flows_binned._clock("btc")
    times = times.dt.as_unit("ns")
    above = _height_at().reindex(times.to_numpy()).to_numpy(float) + n
    confirmed = pd.Series(clock.reindex(above).to_numpy(), index=times.index)
    return confirmed.clip(lower=times).fillna(times + n * flows_binned.BLOCK["btc"])


def has(venue: str) -> bool:
    """Whether `net_in_binned` reads the venue: its clusters on file and its confirmations known."""
    return venue in CONFIRMATIONS and (_venue(venue) / "chain=bitcoin" / "txs.parquet").is_file()


@functools.lru_cache(maxsize=8)
def net_in_binned(venue: str, freq: str, counterparties: tuple[str, ...] | None = COUNTERPARTIES) -> pd.Series:
    """In less out with `counterparties`' clusters, or with every cluster but the venue's own with None,
    per UTC `freq` bin in BTC, tz-naive, on every bin from the first transfer's to the last's."""
    tx = _txs(venue)
    tx = (tx[~tx["counterparty"].isin(_own(venue))] if counterparties is None
          else tx[tx["counterparty"].isin(_peers(counterparties))])
    received = tx["type"] == "received"
    qty = tx["btc"].where(received, -tx["btc"])
    when = tx["time"].dt.as_unit("ns").where(~received, _credited(tx["time"], CONFIRMATIONS[venue]))
    minute = when.dt.floor("min")
    lo, hi = minute.min(), minute.max() + pd.Timedelta("1min")
    usd = prices.minutes("btc", "usdt", "binance", lo.tz_localize("UTC"), hi.tz_localize("UTC"))
    usd.index = usd.index.tz_convert(None)
    price = usd.reindex(usd.index.union(minute.unique())).ffill().reindex(minute).to_numpy()
    kept = pd.Series(qty.to_numpy(), index=minute.to_numpy())[tx["btc"].to_numpy() * price >= MIN_USD]
    grid = pd.date_range(lo.floor(freq), hi.floor(freq), freq=freq)
    return kept.groupby(kept.index.floor(freq)).sum().reindex(grid, fill_value=0.0).rename("NIn_btc")


LABELS = "onchain/labels/corridor_address_labels.parquet"
UPBIT_TRON = rawdata.FLOWS.format(venue="upbit", chain="tron")
UPBIT_ETH = f"{rawdata.FLOWS.format(venue='upbit', chain='ethereum')}/edges.parquet"
SELF = {"bitso": {"Bitso"}, "btcmarkets": {"BTC Markets"}, "btcturk": {"BtcTurk"}, "coinsph": {"Coins.ph"},
        "hashkey": {"HashKey Exchange"}, "max": {"MaiCoin", "MAX"}, "valr": {"VALR"}, "upbit": {"Upbit"}}


def _key(address: pd.Series) -> pd.Series:
    """Tron's base58 is case-sensitive, every other chain's hex is not."""
    return address.where(address.str.startswith("T") & (address.str.len() == 34), address.str.lower())


@functools.cache
def _exchange_of() -> pd.Series:
    labels = pd.read_parquet(rawdata_root() / LABELS, columns=["address", "type", "entity"])
    labels = labels[labels["entity"].isin(set(labels.loc[labels["type"] == "cex", "entity"]))]
    return labels.assign(key=_key(labels["address"])).drop_duplicates("key").set_index("key")["entity"]


def _upbit_tron() -> pd.DataFrame:
    base = rawdata_root() / UPBIT_TRON
    wallets = set(pd.read_parquet(base / "wallets.parquet", columns=["address"])["address"])
    parts = []
    for path in sorted((base / "transfers").glob("*/*.parquet")):
        t = pd.read_parquet(path, columns=["ts_utc", "from_address", "to_address", "usdt"])
        out = t["from_address"].isin(wallets)
        t = t[out != t["to_address"].isin(wallets)]
        out = t["from_address"].isin(wallets)
        parts.append(pd.DataFrame({"ts": t["ts_utc"].dt.tz_convert(None),
                                   "counterparty": t["to_address"].where(out, t["from_address"]),
                                   "qty": t["usdt"].where(out, -t["usdt"]), "chain": "tron"}))
    return pd.concat(parts, ignore_index=True)


def _upbit_eth() -> pd.DataFrame:
    e = pd.read_parquet(rawdata_root() / UPBIT_ETH, columns=["ts_utc", "counterparty", "usdt"])
    return pd.DataFrame({"ts": e["ts_utc"].dt.tz_convert(None), "counterparty": e["counterparty"],
                         "qty": -e["usdt"], "chain": "ethereum"})


def _venue_edges(venue: str) -> pd.DataFrame:
    parts = []
    for chain in venue_usdt.VENUES[venue]:
        path = venue_usdt.EDGES.format(venue=venue, chain=chain)
        e = pd.read_parquet(rawdata_root() / path, columns=["ts_utc", "counterparty", "usdt"])
        parts.append(pd.DataFrame({"ts": e["ts_utc"].dt.tz_convert(None), "counterparty": e["counterparty"],
                                   "qty": -e["usdt"], "chain": chain}))
    return pd.concat(parts, ignore_index=True)


@functools.lru_cache(maxsize=8)
def transfers(venue: str) -> pd.DataFrame:
    """The venue's transfers with exchanges: `ts`, `qty` out less in, `chain`, `exchange`."""
    tx = pd.concat([_upbit_tron(), _upbit_eth()], ignore_index=True) if venue == "upbit" else _venue_edges(venue)
    tx["exchange"] = tx["counterparty"].pipe(_key).map(_exchange_of())
    is_treasury = pd.Series(False, index=tx.index)
    for chain, addresses in FB.TREASURY.items():
        is_treasury |= (tx["chain"] == chain) & tx["counterparty"].isin(addresses)
    keep = tx["exchange"].notna() & ~tx["exchange"].isin(SELF[venue] | {"Tether"}) & ~is_treasury
    return tx.loc[keep, ["ts", "qty", "chain", "exchange"]].sort_values("ts", ignore_index=True)


@functools.lru_cache(maxsize=16)
def reserve_net_btc_binned(venue: str, freq: str, exchanges: tuple[str, ...] | None = None) -> pd.Series:
    """Out less in with exchanges (with `exchanges` alone, if given) per UTC `freq` bin in BTC,
    tz-naive, on every bin from the first transfer's to the last's."""
    tx = transfers(venue)
    tx = tx[tx["exchange"].isin(exchanges)] if exchanges else tx
    tx = tx[tx["qty"].abs() >= MIN_USD]
    valued = venue_usdt._in_btc(tx.groupby(tx["ts"].dt.floor("min"))["qty"].sum())
    grid = pd.date_range(valued.index[0].floor(freq), valued.index[-1].floor(freq), freq=freq)
    return valued.groupby(valued.index.floor(freq)).sum().reindex(grid, fill_value=0.0).rename("dRsv")


VENUES = ("upbit", "btcturk", "btcmarkets", "bitso", "valr")
# Arkham keeps Tether's own USDT, BSC-USD and USDT0 as three tokens; `max` is MAX with MaiCoin.
TOKENS = ("usdt", "bsc_usd", "usdt0")
ENTITIES = {"max": ("max", "maicoin")}
# fetcher onchain.arkham.address_balance: each EVM wallet's Arkham level over every chain it indexes.
WALLETS = "onchain/balance/arkham_address_balance.parquet"
# One address on every EVM chain, so its Arkham level counts the EVM chains the flows leave out.
EVM = ("ethereum", "bsc", "avalanche", "arbitrum_one", "polygon")


def anchor(venue: str) -> pd.Series:
    """Arkham's level at each UTC midnight, every USDT token and entity of the venue summed, a token
    counted as 0 before its first day."""
    parts = []
    for entity in ENTITIES.get(venue, (venue,)):
        for token in TOKENS:
            try:
                parts.append(onchain._reserve_balance(token, entity))
            except KeyError:
                continue
    days = functools.reduce(pd.Index.union, [p.index for p in parts])
    return pd.concat([p.reindex(days).ffill().fillna(0.0) for p in parts], axis=1).sum(axis=1).rename("Reserve")


def wallet_anchor(venue: str) -> pd.Series:
    """Arkham's level of the venue's EVM wallets at each UTC midnight, every USDT token and wallet
    summed, a series counted as 0 before its first day."""
    held = pd.read_parquet(rawdata_root() / WALLETS, filters=[("venue", "==", venue)])
    wide = held.pivot_table(index="date", columns=["address", "asset"], values="balance")
    return wide.asfreq("D").ffill().fillna(0.0).sum(axis=1).rename("Reserve")


def inflow(venue: str, chains: tuple[str, ...] | None = None) -> pd.Series:
    """Each transfer's USDT into the venue's wallets, out negative, at its tz-naive UTC block time;
    on `chains` alone where given."""
    if venue == "upbit":
        tx = rawdata.sql("select timezone('UTC', block_ts) ts, qty, chain from lake.transfers "
                      "where crypto = 'usdt'").df()
        tx["chain"] = tx["chain"].fillna("tron")
    else:
        tx = venue_usdt.transfers(venue, treasury=True, arrival=False)
    if chains is not None:
        tx = tx[tx["chain"].isin(chains)]
    return pd.Series(-tx["qty"].to_numpy(float), index=pd.DatetimeIndex(tx["ts"]))


@functools.lru_cache(maxsize=16)
def level(venue: str, freq: str) -> pd.Series:
    """The reserve at each `freq` bin's start over the days both Arkham and the transfers cover."""
    if venue not in VENUES:
        raise ValueError(f"no reserve path for {venue!r}: its wallets miss part of Arkham's level")
    midnight = anchor(venue)
    flow = inflow(venue)
    lo = max(midnight.index[0], flow.index.min().floor("D"))
    hi = min(midnight.index[-1], flow.index.max().floor("D"))
    grid = pd.date_range(lo, hi + pd.Timedelta("1D"), freq=freq, inclusive="left")
    binned = flow.groupby(flow.index.floor(freq)).sum().reindex(grid, fill_value=0.0)
    day = grid.floor("D")
    before = binned.groupby(day).cumsum() - binned
    return pd.Series(midnight.reindex(day).to_numpy() + before.to_numpy(), index=grid, name="Reserve")
