"""A venue abroad's USDT legs per bin in BTC: dRsv from its own wallets' transfers (fetcher
onchain.venue_usdt_flows on Tron, onchain.venue_usdt_eth_flows on Ethereum, onchain.venue_usdt_evm_flows
on Avalanche, BNB Chain, Arbitrum and Polygon, onchain.venue_usdt_sol_flows on Solana), out less in, the
Tether Treasury's own transfers left
out as `flows_binned` leaves out Upbit's, each at its block; NetSide
from a USDT/fiat book's ticks or candles (`fiat_books`), taker buy less taker sell. The venue's
deposit addresses sit outside its wallets: where fetcher onchain.venue_usdt_deposits has pulled them
on a chain, each deposit of $1,000 and up into one stands in for the address's transfers; every other
inflow comes straight into the wallets, whoever sends it. Either deposit counts at its own block plus
the venue's confirmations and a minute, as `flows_binned` times Upbit's; a withdrawal counts at its
block. NIn
reads the venue's TOP chains whose deposit addresses are pulled for every month of SAMPLE
(`nin_chains`), so every deposit in it is timed by its confirmations, none by a sweep.

Each minute is put in BTC at Binance's BTC/USDT close of that minute, USDT taken as a dollar, where
`in_btc` uses Upbit's own USDT/KRW over BTC/KRW; the MIN_USD floors are `dollars`'."""
from __future__ import annotations

import functools

import pandas as pd

from core.io import fiat, flows_binned as FB, prices, rawdata
from core.io.corridors import MIN_USD
from core.io.rawdata import rawdata_root

# Each venue's chains where Arkham shows it holding USDT, largest first by its wallets' USDT in plus out
# 2024-06..2026-08 (Table A8, `t_usdt_chains`, which checks the order); the reserve level and the chain
# table read every one, NIn the first TOP (`nin_chains`). max is MAX with MaiCoin, one company. Bithumb,
# Korean, is read here as a venue abroad is, its own wallets' flows, where Upbit's come from
# `flows_binned`; Tron holds 99.5% of its Arkham USDT legs 2024-06..2026-08, Ethereum the rest. HashKey
# Exchange's Tron pair is DefiLlama's `hashkey-exchange` list, Arkham leaving it unlabelled. Solana only
# for VALR, whose one Solana hot wallet takes 12% of its USDT inflow 2024-06..2026-09; Upbit, BtcTurk and
# Coinbase move next to none there. Kraken's Arkham wallets move 3, 1 and 0 USDT transfers on BNB Chain,
# Arbitrum and Avalanche, and its Polygon USDT0 starts 2025-09; its Solana is not pulled (no Solana node
# credit, 2026-11-16). The dollar token is Tether's USDT on Tron, Ethereum, Avalanche and
# Solana, Binance's bridged BSC-USD on BNB Chain, USDT0 on Arbitrum and Polygon.
VENUES = {"btcturk": ("tron", "avalanche", "ethereum", "bsc", "arbitrum_one"),
          "max": ("tron", "bsc", "ethereum", "avalanche", "arbitrum_one", "polygon"),
          "coinsph": ("tron", "bsc", "ethereum", "arbitrum_one", "polygon"), "btcmarkets": ("ethereum",),
          "valr": ("tron", "ethereum", "solana"), "bitso": ("tron", "ethereum", "polygon"),
          "hashkey": ("ethereum", "tron", "arbitrum_one"), "coinbase": ("ethereum",),
          "indodax": ("tron", "bsc", "ethereum", "polygon"),
          "bitkub": ("bsc", "tron", "ethereum", "avalanche", "arbitrum_one", "polygon"),
          "coindcx": ("bsc", "tron", "ethereum"), "bithumb": ("tron", "ethereum"),
          "kraken": ("ethereum", "tron", "polygon")}
TOP = 3
# The months fetcher's deposit pulls span (Dagster's usdt_deposits_<chain> partitions).
SAMPLE = pd.period_range("2024-06", "2026-08", freq="M")
# A chain read only before a date: CoinDCX's 13 self-disclosed Tron wallets go quiet from 2026-02
# while its Ethereum and BNB Chain flows run on, and Arkham holds CoinDCX Tron addresses no list
# names, so its Tron counts through January 2026.
UNTIL = {("coindcx", "tron"): pd.Timestamp("2026-02-01", tz="UTC")}
EDGES = f"{rawdata.FLOWS}/edges.parquet"
# Each venue's published USDT deposit confirmations, each a block on top of the deposit's own, as
# `flows_binned` counts Upbit's: MAX's and HashKey's public APIs, CoinDCX's currencies API, Coins.ph's
# support article, Bitso's and Bitkub's fee pages (read 2026-11-11), Coinbase Exchange's currencies
# API and BtcTurk's help article 502 of 2026-07-14, ERC20 and Avalanche C-Chain only (2026-11-15).
# Read in Wayback copies: Indodax's Academy article (2021-02-05, edited 2023-08-08) gives USDT 12 on
# ERC20 and 20 on TRC20, its blog post "Indodax Support BEP20" (2021-07-08, edited 2022-06-09) 12 on
# BEP20, written for BNB. BtcTurk's article 502 has no TRC20 row, though
# https://api.btcturk.com/api/v2/server/exchangeinfo has Trc20Usdt deposits on; its predecessor of
# 2021-03-21 (bilgibankasi.pro.btcturk.com/hc/en-us/articles/360013453117, copies 2021-06-22 and
# 2022-05-20) gives TRC20 USDT 5: "5 blocks must be created after the block that your transaction is
# confirmed". Its 2023-09-29 copy has four "Tether (USDT)" rows at 2, no network named. VALR's help
# article 360029561452 says only "a certain number of block confirmations" in every Wayback copy from
# 2022-12-10 to 2026-10-25; its last count, "Ethereum (ETH) - 15 confirmations", is in the copies of
# 2022-05-17 and 2022-09-28 (30 to 2021-11-27). Kraken's support article 203325283 (read 2026-11-16)
# gives USDT 20 on Tron and Avalanche, 250 on Polygon.
CONFIRMATIONS = {("btcturk", "ethereum"): 6, ("btcturk", "tron"): 5, ("valr", "ethereum"): 15,
                 ("max", "tron"): 20, ("max", "ethereum"): 64, ("max", "bsc"): 15, ("max", "avalanche"): 30,
                 ("max", "arbitrum_one"): 3360, ("max", "polygon"): 256,
                 ("hashkey", "tron"): 20, ("hashkey", "ethereum"): 32, ("hashkey", "arbitrum_one"): 64,
                 ("coinsph", "tron"): 19, ("coinsph", "ethereum"): 12, ("coinsph", "bsc"): 15,
                 ("coinsph", "arbitrum_one"): 12, ("coinsph", "polygon"): 300,
                 ("bitso", "tron"): 10, ("bitso", "ethereum"): 12, ("bitso", "polygon"): 10,
                 ("coindcx", "tron"): 1, ("coindcx", "ethereum"): 12,
                 ("bitkub", "tron"): 20, ("bitkub", "ethereum"): 20, ("bitkub", "bsc"): 10,
                 ("indodax", "tron"): 20, ("indodax", "ethereum"): 12, ("indodax", "bsc"): 12,
                 ("coinbase", "ethereum"): 14, ("btcturk", "avalanche"): 20,
                 ("bitkub", "arbitrum_one"): 30, ("bitkub", "polygon"): 300, ("bitkub", "avalanche"): 2,
                 ("bitkub", "solana"): 1,
                 ("kraken", "tron"): 20, ("kraken", "avalanche"): 20, ("kraken", "polygon"): 250}
# A count that changed within SAMPLE, each from the first Wayback copy printing it, the earliest
# carried back: Kraken's USDT on Ethereum is "Approximately 70 confirmations" in every copy of
# article 203325283 from 2024-04-13 to 2025-01-15 and 30 from 2025-01-22 to 2026-09-12 (read
# 2026-12-07); "typically after 64-96" only from 2026-10-15.
DATED = {("kraken", "ethereum"): pd.Series([70, 30],
                                           index=pd.to_datetime(["2024-04-13", "2025-01-22"], utc=True))}
# VALR's on Tron and Solana (Solana's then Bitkub's 1, the one published there), BTC Markets',
# BtcTurk's on Arbitrum and CoinDCX's on BNB Chain are unpublished: such a deposit waits the median of
# the counts published on its chain. Searched again 2026-11-16 (APIs, help centres, Wayback):
#   VALR: https://api.valr.com/v1/public/currencies gives no count, nor does its help article
#     13171357223836, USDT's networks (copy 2024-09).
#   BTC Markets: https://api.btcmarkets.net/v3/assets has no count; "as shown on the deposit page":
#     https://support.btcmarkets.net/hc/en-us/articles/360029972154-Missing-crypto-deposit
#   CoinDCX: https://api.coindcx.com/api/v1/currencies gives USDT on BEP20 "confirmations": null, as
#     every BNB Chain token there.
# A DATED count enters the median by its latest.
PUBLISHED_MEDIAN = pd.Series(CONFIRMATIONS | {pair: held.iloc[-1] for pair, held in DATED.items()}
                             ).groupby(level=1).median()
# Tron's, Ethereum's and Solana's blocks as `flows_binned` spaces Upbit's. The other chains' changed
# within the sample (BNB Chain's from 3 to 0.45 seconds at its forks, Polygon's from 2.15 to 1.5,
# Avalanche's from about 2 to 1), so each day's is measured on the venues' own transfers there.
BLOCK = {"tron": FB.BLOCK["usdt"], "ethereum": FB.BLOCK["eth"], "solana": FB.BLOCK["sol"]}


@functools.cache
def nin_chains(venue: str) -> tuple[str, ...]:
    """The venue's TOP chains whose deposit months cover SAMPLE, the chains its NIn reads."""
    return tuple(chain for chain in VENUES[venue][:TOP] if set(SAMPLE) <= rawdata.pulled(venue, chain))


@functools.cache
def _block_time(chain: str) -> pd.Series:
    """Each UTC day's time per block on `chain`, from every venue's USDT transfers there."""
    files = sorted(rawdata_root().glob(EDGES.format(venue="*", chain=chain)))
    if not files:
        raise ValueError(f"no blocks to time {chain} by")
    blocks = pd.concat([pd.read_parquet(f, columns=["block", "ts_utc"]) for f in files]).drop_duplicates("block")
    day = blocks.groupby(blocks["ts_utc"].dt.floor("D")).agg(
        b0=("block", "min"), b1=("block", "max"), t0=("ts_utc", "min"), t1=("ts_utc", "max"))
    day = day[day["b1"] > day["b0"]]
    return (day["t1"] - day["t0"]) / (day["b1"] - day["b0"])


def confirmations(venue: str, chain: str) -> pd.Series:
    """The venue's deposit confirmations on `chain` by the UTC date each holds from: DATED's, else
    its published count, or the chain's published median where it has none, from SAMPLE's start."""
    if (venue, chain) in DATED:
        return DATED[venue, chain]
    count = CONFIRMATIONS.get((venue, chain), PUBLISHED_MEDIAN.get(chain))
    if count is None:
        raise ValueError(f"no published deposit confirmations on {chain}")
    return pd.Series([count], index=pd.DatetimeIndex([SAMPLE[0].start_time], tz="UTC"))


def _credit(venue: str, chain: str, ts: pd.Series) -> pd.Series:
    """How long after its own block, at `ts`, each deposit reaches the venue's books: the
    confirmations holding at `ts`, then a minute's processing, as `flows_binned` times Upbit's."""
    held = confirmations(venue, chain)
    at = (held.index.searchsorted(pd.DatetimeIndex(ts), side="right") - 1).clip(0)
    count = pd.Series(held.to_numpy()[at], index=ts.index)
    if chain in BLOCK:
        block = pd.Series(BLOCK[chain], index=ts.index)
    else:
        daily = _block_time(chain)
        days = ts.dt.floor("D")
        block = days.map(daily.reindex(daily.index.union(pd.DatetimeIndex(days.unique()))).ffill().bfill())
    return count * block + FB.DEPOSIT_LAG


def _deposited(venue: str, chain: str, edge: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """`edge` less the wallets' transfers with the venue's deposit addresses, and the deposits into
    those addresses at their own block, the part each address sends on to the wallets, as
    `flows_binned` books Upbit's; `edge` and no deposit where no month was pulled on the chain. The
    months hold only deposits of $1,000 and up, so an address that took none leaves NIn with its
    sweeps."""
    found = rawdata.months(venue, chain, "addresses", ["address", "out_usdt", "to_wallets"])
    if found is None:
        return edge, edge.iloc[:0].drop(columns="txid")
    reaching = rawdata.reaching(found)
    own = set(reaching[reaching >= FB.DEPOSIT_SHARE].index)
    # Two months' windows share the days between their sweeps: a deposit there is pulled twice.
    deposits = rawdata.months(venue, chain, "deposits", ["txid", "ts_utc", "address", "from_address", "usdt"])
    deposits = deposits.drop_duplicates(["txid", "address"])
    deposits = deposits[deposits["address"].isin(own)]
    links = rawdata.months(venue, chain, "links", ["txid", "address"])
    swept = set(links.loc[links["address"].isin(own), "txid"])
    added = pd.DataFrame({"ts_utc": deposits["ts_utc"], "counterparty": deposits["from_address"],
                          "usdt": deposits["usdt"] * deposits["address"].map(reaching.clip(upper=1.0))})
    # A deposit address's transfers leave in every month, the ones no month's links name too.
    return edge[~edge["txid"].isin(swept) & ~edge["counterparty"].isin(own)], added


def _at_arrival(venue: str, chain: str, edge: pd.DataFrame) -> pd.DataFrame:
    """`edge` with each deposit `_credit` after its own block, whether it came through a deposit
    address (`_deposited`) or straight into the wallets; a withdrawal at its block."""
    kept, added = _deposited(venue, chain, edge)
    timed = pd.concat([kept.drop(columns="txid"), added], ignore_index=True)
    inflow = timed["usdt"] > 0
    timed.loc[inflow, "ts_utc"] += _credit(venue, chain, timed.loc[inflow, "ts_utc"])
    return timed


@functools.cache
def transfers(venue: str, treasury: bool = False, arrival: bool = True) -> pd.DataFrame:
    """Each transfer at its block time `ts`, tz-naive UTC, `qty` out less in, and its `chain`; the
    Tether Treasury's own transfers kept only with `treasury`, as a reserve level needs them; a
    deposit when it reaches the venue's books (`_at_arrival`) unless `arrival` is False, which keeps
    the wallets' own transfers at their blocks, as Arkham's wallet level moves. Every chain in VENUES."""
    if venue not in VENUES:
        raise ValueError(f"no USDT records for {venue!r}")
    parts = []
    for chain in VENUES[venue]:
        path = EDGES.format(venue=venue, chain=chain)
        edge = pd.read_parquet(rawdata_root() / path, columns=["txid", "ts_utc", "counterparty", "usdt"])
        if arrival:
            edge = _at_arrival(venue, chain, edge)
        else:
            edge = edge.drop(columns="txid")
        if (venue, chain) in UNTIL:
            edge = edge[edge["ts_utc"] < UNTIL[venue, chain]]
        if not treasury:
            edge = edge[~edge["counterparty"].isin(FB.TREASURY.get(chain, ()))]
        parts.append(pd.DataFrame({"ts": edge["ts_utc"].dt.tz_convert(None), "qty": -edge["usdt"],
                                   "chain": chain}))
    return pd.concat(parts, ignore_index=True).sort_values("ts", ignore_index=True)


def _floored(minute: pd.Series) -> pd.Series:
    """Each minute's USDT net, under MIN_USD a zero."""
    return minute.where(minute.abs() >= MIN_USD, 0.0)


def _in_btc(minute: pd.Series, floored: bool = True, crypto: str = "usdt") -> pd.Series:
    """Each tz-naive minute's net in `crypto`, valued in USDT at Binance's `crypto`/USDT close and
    `_floored` unless `floored` is off, at Binance's BTC/USDT close of its minute, the last close
    carried."""
    lo, hi = minute.index[0], minute.index[-1] + pd.Timedelta("1min")

    def close(asset: str) -> pd.Series:
        bars = prices.minutes(asset, "usdt", "binance", lo.tz_localize("UTC"), hi.tz_localize("UTC"))
        bars.index = bars.index.tz_convert(None)
        return bars.reindex(bars.index.union(minute.index)).ffill().reindex(minute.index)

    usdt = minute if crypto == "usdt" else minute * close(crypto)
    return (_floored(usdt) if floored else usdt) / close("btc")


def _nin_transfers(venue: str) -> pd.DataFrame:
    """The venue's transfers on its `nin_chains`, a transfer under MIN_USD left out."""
    tx = transfers(venue)
    return tx[tx["chain"].isin(nin_chains(venue)) & (tx["qty"].abs() >= MIN_USD)]


def _reserve_minutes(venue: str) -> pd.Series:
    """The venue's USDT out less in per tz-naive minute on its `nin_chains`."""
    tx = _nin_transfers(venue)
    return tx.groupby(tx["ts"].dt.floor("min"))["qty"].sum()


def _moved(valued: pd.Series, freq: str) -> pd.Series:
    """dRsv per UTC `freq` bin with a transfer, tz-naive."""
    return valued.groupby(valued.index.floor(freq)).sum().rename("dRsv")


def _per_bin(valued: pd.Series, freq: str) -> pd.Series:
    """`_moved` on every bin from the first minute's to the last's, a bin without a transfer a zero,
    for the fits."""
    grid = pd.date_range(valued.index[0].floor(freq), valued.index[-1].floor(freq), freq=freq)
    return _moved(valued, freq).reindex(grid, fill_value=0.0)


@functools.lru_cache(maxsize=4)
def reserve_net_btc_binned(venue: str, freq: str, floored: bool = True) -> pd.Series:
    """dRsv per UTC `freq` bin, out less in, in BTC: a transfer under MIN_USD left out, a minute's
    net under it a zero, or as it came with `floored` off."""
    return _per_bin(_in_btc(_reserve_minutes(venue), floored), freq)


@functools.lru_cache(maxsize=4)
def reserve_net_usdt_binned(venue: str, freq: str, floored: bool = True) -> pd.Series:
    """`reserve_net_btc_binned` in USDT itself, for a fit on USDT alone; each minute's net as it
    came with `floored` off."""
    minute = _reserve_minutes(venue)
    return _per_bin(_floored(minute) if floored else minute, freq)


@functools.lru_cache(maxsize=4)
def reserve_sides_usdt_binned(venue: str, freq: str) -> pd.DataFrame:
    """The venue's USDT Out and In per UTC `freq` bin in USDT, its withdrawals and deposits apart, on
    the bins of its unfloored `reserve_net_usdt_binned`, a bin without one a zero."""
    tx = _nin_transfers(venue)
    grid = reserve_net_usdt_binned(venue, freq, floored=False).index

    def side(qty: pd.Series) -> pd.Series:
        minute = qty.groupby(tx.loc[qty.index, "ts"].dt.floor("min")).sum()
        return _moved(minute, freq).reindex(grid, fill_value=0.0)

    return pd.DataFrame({"Out": side(tx["qty"][tx["qty"] > 0]), "In": side(-tx["qty"][tx["qty"] < 0])})


@functools.lru_cache(maxsize=4)
def reserve_net_usdt_moved(venue: str, freq: str) -> pd.Series:
    """`reserve_net_usdt_binned` on the bins with a transfer alone, none filled with zero and no
    minute floored, for summary statistics."""
    return _moved(_reserve_minutes(venue), freq)


@functools.lru_cache(maxsize=8)
def net_side_btc_binned(book: str, freq: str) -> pd.Series:
    """NetSide per UTC `freq` bin with a trade on the `fiat_books` book, taker buy less taker sell, in
    BTC, tz-naive, no minute floored, as the exchange tables read Upbit's."""
    valued = _in_btc(fiat.net_side_minutes(book), floored=False)
    return valued.groupby(valued.index.floor(freq)).sum().rename("NetSide")
