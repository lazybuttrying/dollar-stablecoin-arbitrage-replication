"""Upbit's own on-chain transfers, one row each at its own time, from the lake's `transfers` (fetcher
`lake.transfers`, built from each chain's records under `onchain/`): the block's time, its height
where the records carry it, out less in, a `staking` flag and the counterparty where named.
Tz-naive UTC. A move inside Upbit's wallets nets out.

Each transfer is timed when Upbit's books move: a withdrawal at its block, and a deposit
DEPOSIT_LAG after Upbit's CONFIRMATIONS, each a block mined on top of the one holding it: BTC's at
those blocks' own timestamps, the other chains' BLOCK apart on average.
"""
from __future__ import annotations

import functools

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc

from core.io import corridors, onchain, rawdata
from core.io.rawdata import rawdata_root

# Each block's own timestamp by height, for the chains whose blocks come irregularly, with the file's
# height and time columns. ETH's covers the blocks of Upbit's own ETH and Ethereum USDT records from
# 2024-06 and the confirming blocks above their deposits; before, ETH is at the average.
CLOCKS = {"btc": ("onchain/btc/btc_block_totals.parquet", "height", "time_utc"),
          "doge": ("onchain/doge/doge_blocks.parquet", "height", "time_utc"),
          "eth": ("onchain/eth/block_times.parquet", "block", "ts_utc")}
# Upbit staking its own crypto, flagged `staking` in the lake and left out here: ETH's 32-ETH
# validator deposits, SOL's stake and vote transactions and its staking relays.
STAKING = {"eth", "sol"}
# USDT's two networks, each confirmed as its own chain is.
USDT_CHAINS = {"tron": "usdt", "ethereum": "eth"}
# Tether Treasury and the multisig minting into it, on each chain; their own transfers with Upbit's
# wallets are left out here: issuance, redemption and chain swaps, not trading. Griffin and Shams
# (2020) keep it apart too, their `netflow_aggplbt` the flows between exchanges and `issuance` "The
# aggregate monthly Bitcoin-denominated flow of Tether from the Tether treasury to Bitfinex"
# (Code.do lines 16 and 26).
TREASURY = {"tron": {"TKHuVq1oKVruCGLvqVexFs6dawKv6fQgFs", "TBPxhVAsuzoFnKyXtc1o2UySEydPHgATto"},
            "ethereum": {"0x5754284f345afc66a98fbb0a0afe71e0f007b949",
                         "0xc6cde7c39eb2f0f0095f41570af89efc2c1ea828"}}
# Upbit's deposit addresses sit outside the ETH, SOL, DOGE and USDT wallets, so the wallets see a
# deposit only when Upbit moves it in: ETH a median 17.5 and SOL 13.1 minutes after it lands (Binance ->
# Upbit, 2025-11/12), DOGE 93 (DOGE-weighted), Tron USDT 5.5, Ethereum USDT 12.4 (2024-06..2026-09).
# Fetched apart (fetcher onchain.upbit_{eth,sol,doge,usdt}_deposits, every address with a $1,000 move;
# Ethereum USDT's onchain.venue_usdt_deposits, a month at a time; DOGE's each move's spent outputs,
# `moved_by`), an address that sent DEPOSIT_SHARE of its crypto to Upbit's wallets is a deposit
# address: its moves and the wallets' gas top-ups into it are Upbit's own and leave the rows. Each
# deposit into it counts at its own block, as Table A4 books it, if one deposit into it reached
# corridors.MIN_USD, and none does otherwise: no transfer is timed at Upbit's move.
DEPOSITS = {"eth": "onchain/eth/upbit_deposits", "sol": "onchain/sol/upbit_deposits",
            "doge": "onchain/doge/upbit_deposits", "usdt": "onchain/stablecoin/upbit_usdt_deposits"}
# USDT's above is Tron's; Ethereum's is pulled a month at a time as a venue abroad's (`deposit_months`).
USDT_ETHEREUM = ("upbit", "ethereum")
# A deposit address can send a little to wallets the records do not hold, so 0.9 of what it sends
# reaching the wallets makes one.
DEPOSIT_SHARE = 0.9
# Each chain's own records naming each party, for the domestic shares where the lake names none.
PARTIES = {"btc": "onchain/btc/upbit_flows", "eth": "onchain/eth/upbit_flows",
           "sol": "onchain/sol/upbit_flows", "doge": "onchain/doge/upbit_flows"}
# Upbit's minimum deposit confirmations (its `minimum_deposit_confirmations`, read 2026-10-21; USDT
# on Tron), counted as blocks on top of the transfer's own: the 2025 hack's BTC deposits move the
# crypto premium after the next block, not after their own (t_vehicle_reversal).
CONFIRMATIONS = {"btc": 1, "eth": 36, "usdt": 1, "xrp": 1, "doge": 6, "sol": 1}
BLOCK = {"btc": pd.Timedelta(minutes=10), "eth": pd.Timedelta(seconds=12),
         "usdt": pd.Timedelta(seconds=3), "xrp": pd.Timedelta(seconds=4),
         "doge": pd.Timedelta(minutes=1), "sol": pd.Timedelta(milliseconds=400)}
DEPOSIT_LAG = pd.Timedelta(minutes=1)        # Upbit's own deposit processing after the confirmations
# A BTC deposit less what its deposit address sent elsewhere, under 100 sat, is none.
MIN_QTY = 1e-6


@functools.cache
def _clock(crypto: str) -> pd.Series:
    """Each block's own timestamp by height, tz-naive UTC."""
    path, height, time = CLOCKS[crypto]
    blocks = pd.read_parquet(rawdata_root() / path, columns=[height, time])
    return blocks.set_index(height)[time].dt.tz_convert(None).dt.as_unit("ns").sort_index()


def _on_top(crypto: str, heights: pd.Series, ts: pd.Series) -> pd.Series:
    """When the blocks at `heights` have Upbit's CONFIRMATIONS on top: the confirming block's own
    timestamp, never before the transfer's own block (miners stamp their blocks, so a later one can
    read earlier, about 1%), or the average where no height or no confirming block is on file."""
    n = CONFIRMATIONS[crypto]
    above = heights.astype("Float64").to_numpy(float, na_value=float("nan")) + n
    confirmed = pd.Series(_clock(crypto).reindex(above).to_numpy(), index=ts.index)
    return confirmed.clip(lower=ts).fillna(ts + n * BLOCK[crypto])


def _upbit_wallets(base: str) -> set[str]:
    path = rawdata_root() / base
    if (path / "wallets.parquet").is_file():
        wallets = pd.read_parquet(path / "wallets.parquet")
        return set(wallets.loc[wallets["role"] != "relay", "address"])
    return set(pd.read_parquet(path / "addresses.parquet")["address"])


@functools.cache
def _domestic(crypto: str) -> pd.DataFrame:
    """Per transaction of Upbit's wallets, the share of what left it that another Korean venue got
    and of what reached it that one sent, from their records naming each party."""
    base = PARTIES[crypto]
    own = _upbit_wallets(base)
    if crypto == "eth":
        rows = pd.concat([pd.read_parquet(p, columns=["txid", "trace", "from_address", "to_address", "eth"])
                          for p in (rawdata_root() / base / "traces").glob("*/*.parquet")],
                         ignore_index=True).drop_duplicates(["txid", "trace"])
        out, into = rows["from_address"].isin(own), rows["to_address"].isin(own)
        edge = out ^ into
        rows, out = rows[edge], out[edge]
        party = rows["to_address"].where(out, rows["from_address"])
        return onchain.shares(rows["txid"], party, rows["eth"].where(out, -rows["eth"]))
    if crypto == "btc":
        rows = pd.concat([pd.read_parquet(p) for p in (rawdata_root() / base / "txs").glob("*.parquet")],
                         ignore_index=True).drop_duplicates(["txid", "side", "n"])
        rows = rows[~rows["address"].isin(own)]
        got = rows["sat"].where(rows["side"] == "out", -rows["sat"])
        return onchain.shares(rows["txid"], rows["address"], got)
    if crypto == "doge":
        # Its parties are on file only for the hot wallets' transactions of 1M DOGE and up.
        rows = pd.read_parquet(rawdata_root() / base / "counterparties.parquet")
    else:
        rows = pd.concat([pd.read_parquet(p, columns=["txid", "address", crypto])
                          for p in (rawdata_root() / base / "txs").glob("*/*.parquet")],
                         ignore_index=True).drop_duplicates(["txid", "address"])
    rows = rows[~rows["address"].isin(own)]
    return onchain.shares(rows["txid"], rows["address"], rows[crypto])


def _records(crypto: str):
    """Upbit's deposit records for the crypto, one set per chain pulled apart: the chain (USDT's
    only), each address's `to_wallets`, the deposits into the addresses, and a reader of the links
    between them and Upbit's wallets."""
    base = rawdata_root() / DEPOSITS[crypto]
    found = pd.read_parquet(base / "addresses.parquet", columns=["address", "to_wallets"])
    yield ("tron" if crypto == "usdt" else None, found.set_index("address")["to_wallets"],
           pd.read_parquet(base / "deposits.parquet"), lambda: pd.read_parquet(base / "links.parquet"))
    if crypto != "usdt":
        return
    found = rawdata.months(*USDT_ETHEREUM, "addresses", ["address", "out_usdt", "to_wallets"])
    if found is None:
        return
    # Two months' spans share the days between their sweeps: a deposit there is pulled twice. The
    # months' deposits carry no height; their transfers do.
    deposits = rawdata.months(*USDT_ETHEREUM, "deposits").drop_duplicates(["txid", "address"])
    blocks = rawdata.months(*USDT_ETHEREUM, "transfers", ["txid", "to_address", "block"])
    blocks = blocks.drop_duplicates(["txid", "to_address"]).rename(columns={"to_address": "address"})
    yield ("ethereum", rawdata.reaching(found),
           deposits.merge(blocks, on=["txid", "address"], how="left"),
           lambda: rawdata.months(*USDT_ETHEREUM, "links", ["txid", "address"]))


def _among(values: pd.Series, members) -> np.ndarray:
    """`values.isin(members)`, matched in Arrow: pandas' isin on text makes a Python object of each
    value, tens of millions over USDT's or XRP's transfers."""
    found = pa.array(values)
    wanted = pa.array(members if isinstance(members, pd.Series) else list(members), type=found.type)
    if isinstance(wanted, pa.ChunkedArray):
        wanted = wanted.combine_chunks()
    return np.asarray(pc.is_in(found, value_set=wanted).fill_null(False), dtype=bool)


def _with_deposits(crypto: str, tx: pd.DataFrame) -> pd.DataFrame:
    """The wallets' rows less their moves with Upbit's own deposit addresses, plus each deposit into
    them at its own block, the part of it that its address then sends on to Upbit's wallets."""
    # Upbit's staking relays sit outside its wallets yet are its own (`wallets.parquet`'s `relay`),
    # so what reaches them is no customer's deposit.
    listed = (set(pd.read_parquet(rawdata_root() / PARTIES[crypto] / "wallets.parquet")["address"])
              if crypto in PARTIES else set())
    added = []
    # The rows each record set leaves out, dropped once at the end: filtering per set copied millions
    # of rows of text each time.
    gone = np.zeros(len(tx), dtype=bool)
    for chain, reaching, deposits, links in _records(crypto):
        addresses = set(reaching[reaching >= DEPOSIT_SHARE].index) - listed
        deposits = deposits[deposits["address"].isin(addresses)]
        when = pd.to_datetime(deposits["ts_utc"], utc=True).dt.tz_convert(None)
        big = ~(corridors.transfer_dollars(crypto, when, deposits[crypto]) < corridors.MIN_USD)
        share = deposits["address"].map(reaching.clip(upper=1.0))
        deposits = deposits.assign(**{crypto: deposits[crypto] * share})
        if "moved_by" in deposits:
            # A UTXO move can spend several addresses' deposits: each deposit address's part leaves
            # its row, the rest stays at the move.
            moved = deposits.groupby("moved_by")[crypto].sum()
            tx = tx.assign(qty=tx["qty"] + tx["txid"].map(moved).fillna(0.0))
        else:
            linked = links()
            txids = linked["txid"][_among(linked["address"], addresses)]
            gone |= _among(tx["txid"], txids) | _among(tx["counterparty"], addresses)
        # Only an address one of whose deposits reached corridors.MIN_USD, whichever the crypto, puts its
        # deposits in.
        deposits = deposits[deposits["address"].isin(set(deposits.loc[big, "address"]))]
        ts = pd.to_datetime(deposits["ts_utc"], utc=True).dt.tz_convert(None).astype("datetime64[ns]")
        height = (deposits["block"] if crypto in CLOCKS or chain == "ethereum"
                  else pd.Series(pd.NA, index=deposits.index))
        domestic = _among(deposits["from_address"], onchain.addresses()).astype(float)
        rows = pd.DataFrame({"ts": ts, "block_height": height.astype("Int64"), "qty": -deposits[crypto],
                             "domestic": domestic})
        added.append(rows.assign(chain=chain) if chain else rows)
    tx = tx.loc[~gone, ["ts", "block_height", "qty", "chain", "domestic"]]
    tx = tx.assign(ts=tx["ts"].astype("datetime64[ns]"), block_height=tx["block_height"].astype("Int64"))
    return pd.concat([tx, *added], ignore_index=True)


@functools.cache
def transfers(crypto: str) -> pd.DataFrame:
    """Each transfer at its block time `ts` and its booking time `ts_adj` (`booked`), `qty` out
    less in in the crypto's units: a withdrawal positive, a deposit negative; `domestic`, the share
    of it another Korean venue took or sent (a batch can pay several parties)."""
    if crypto not in CONFIRMATIONS:
        raise ValueError(f"no transfer records for {crypto!r}")
    where = f"crypto = '{crypto}'"
    if crypto in STAKING:
        where += " and not staking"
    if crypto == "usdt":
        treasury = ", ".join(f"'{address}'" for address in sorted(set().union(*TREASURY.values())))
        where += f" and (counterparty is null or counterparty not in ({treasury}))"
    # A transaction id only where rows are matched by it: XRP's 28 million would hold 2 GB of them.
    text = "counterparty, txid" if crypto in {*PARTIES, *DEPOSITS} else "counterparty"
    tx = rawdata.frame(f"""select timezone('UTC', block_ts) ts, block_height, qty, chain, {text}
                        from lake.transfers where {where}""")
    if crypto == "btc":
        internal, leaked = onchain.of_btc()
        tx = tx[~tx["txid"].isin(internal)]
        kept = tx["qty"] + tx["txid"].map(leaked).fillna(0.0)
        tx = tx.assign(qty=kept.where(tx["qty"] >= 0, kept.clip(upper=0.0)))
        tx = tx[tx["qty"].abs() > MIN_QTY]
    if crypto in PARTIES:
        tx = tx.assign(domestic=onchain.share_of(_domestic(crypto), tx["txid"], tx["qty"]))
    else:
        tx = tx.assign(domestic=_among(tx["counterparty"], onchain.addresses()).astype(float))
    if crypto in DEPOSITS:
        tx = _with_deposits(crypto, tx)
    tx = tx.reset_index(drop=True)
    ts, qty = tx["ts"], tx["qty"]
    height = None
    if crypto in ("btc", "usdt"):
        height = tx["block_height"]
    elif crypto in CLOCKS:
        # Upbit's wallet records carry no height: each sits in the block stamped at its time. A
        # deposit carries its own.
        height = pd.Series(_clock(crypto).index, index=_clock(crypto).to_numpy())
        height = pd.Series(height[~height.index.duplicated()].reindex(ts.to_numpy()).to_numpy(),
                           index=ts.index)
        height = pd.Series(tx["block_height"].astype("Float64").to_numpy(float, na_value=float("nan")),
                           index=ts.index).fillna(height)
    at = confirmed(crypto, ts, height, tx["chain"])
    frame = pd.DataFrame({"ts": ts.to_numpy(), "qty": qty.to_numpy(),
                          "domestic": tx["domestic"].to_numpy(float),
                          "chain": (tx["chain"].fillna("tron") if crypto == "usdt"
                                    else tx["chain"]).to_numpy()})
    ts_adj = booked(frame["ts"], pd.Series(at.to_numpy()), frame["qty"] < 0)
    return frame.assign(ts_adj=ts_adj).sort_values("ts_adj", ignore_index=True)


def confirmed(crypto: str, ts: pd.Series, height: pd.Series | None = None,
              chain: pd.Series | None = None) -> pd.Series:
    """When Upbit's CONFIRMATIONS are in on transfers in blocks at `ts`: the confirming block's own
    timestamp where `height` places them, USDT's by its `chain`, the others BLOCK apart on average."""
    if crypto == "usdt":
        # Ethereum's USDT waits for Ethereum's confirmations, at its blocks' own times where `height`
        # places it, Tron's for Tron's; a chain the lake does not carry (Arkham's few Solana and
        # Avalanche deposits) as Tron's.
        network = chain.fillna("tron").map(USDT_CHAINS).fillna("usdt")
        wait = {c: CONFIRMATIONS[c] * BLOCK[c] for c in {*USDT_CHAINS.values(), "usdt"}}
        at = ts + network.map(wait)
        if height is not None:
            on_ethereum = network.eq("eth")
            at[on_ethereum] = _on_top("eth", height, ts)[on_ethereum]
        return at
    if height is not None:
        return _on_top(crypto, height, ts)
    return ts + CONFIRMATIONS[crypto] * BLOCK[crypto]


def booked(block: pd.Series, confirmed: pd.Series, deposit: pd.Series) -> pd.Series:
    """When Upbit's books move for transfers in blocks at `block`: a deposit DEPOSIT_LAG after
    `confirmed`, when Upbit's confirmations are in, a withdrawal at its block."""
    return (confirmed + DEPOSIT_LAG).where(deposit, block)


def bins(crypto: str, freq: str) -> pd.DatetimeIndex:
    """The `freq` bins the records cover; a covered bin with no transfer is a zero."""
    if crypto == "xrp":
        return onchain.bins("upbit", freq)
    ts = transfers(crypto)["ts_adj"]
    return pd.date_range(ts.min().floor(freq), ts.max().floor(freq), freq=freq)
