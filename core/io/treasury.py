"""Tether Treasury's transfers with its named counterparties on Tron and Ethereum, and how much of
each is a leg of a chain swap: USDT handed to the Treasury on one chain and paid back to the same
counterparty on the other.

Tether Treasury's issuances straight to a venue: every Treasury -> venue transfer net of the chain
swap it pays back (USDT the venue handed the Treasury on the other chain, `treasury_legs`), those of
at least ISSUANCE_MIN within MERGE of the first one taken together, and the hours AFTER of each,
Griffin and Shams's 72 hours after a Tether issuance (Code.do's after_auth). A swap moves the venue's
USDT from one chain to the other and buys none. Upbit's are those into its Tron wallets; another
venue's those on either chain."""
from __future__ import annotations

from collections import deque

import pandas as pd

from core.io import flows_binned as FB
from core.io.rawdata import rawdata_root


STABLE = "onchain/stablecoin"
COUNTERPARTIES = f"{STABLE}/treasury_counterparties.parquet"
TRANSFERS = {"tron": f"{STABLE}/tron_treasury_transfers.parquet",
             "ethereum": f"{STABLE}/eth_treasury_transfers.parquet"}
FLOOR = 1.0  # below it are address-poisoning dust transfers
# The pay-back lands minutes after the hand-in, at times in several lots; 6 h takes those in.
WINDOW = pd.Timedelta(hours=6)
SWAPS = {"eth_to_tron": (("ethereum", "to_treasury"), ("tron", "from_treasury")),
         "tron_to_eth": (("tron", "to_treasury"), ("ethereum", "from_treasury"))}


def legs() -> pd.DataFrame:
    """Every transfer of at least FLOOR USDT between a chain's Treasury and a named address, oldest
    first: `chain`, `name`, `address`, `direction` (`from_treasury`, `to_treasury`), `ts_utc`, `usdt`."""
    parts = []
    for chain, path in TRANSFERS.items():
        sent = pd.read_parquet(rawdata_root() / path,
                               columns=["ts_utc", "from_address", "to_address", "usdt"])
        inside = FB.TREASURY[chain]   # each chain's Treasury and its multisig, taken as one
        out = sent["from_address"].isin(inside) & ~sent["to_address"].isin(inside)
        back = sent["to_address"].isin(inside) & ~sent["from_address"].isin(inside)
        parts += [sent[out].assign(chain=chain, address=sent.loc[out, "to_address"],
                                   direction="from_treasury"),
                  sent[back].assign(chain=chain, address=sent.loc[back, "from_address"],
                                    direction="to_treasury")]
    names = pd.read_parquet(rawdata_root() / COUNTERPARTIES,
                            columns=["chain", "address", "direction", "name"]).dropna()
    leg = pd.concat(parts, ignore_index=True)
    leg = leg[leg["usdt"] >= FLOOR].merge(names, on=["chain", "address", "direction"])
    return leg[["chain", "name", "address", "direction", "ts_utc", "usdt"]].sort_values(
        "ts_utc", ignore_index=True)


def swapped(leg: pd.DataFrame) -> pd.DataFrame:
    """Per leg of `legs()`, the USDT of it matched, per SWAPS column, to legs of the same name
    on the other side of that swap within WINDOW; zero where nothing matches."""
    out = pd.DataFrame(0.0, index=leg.index, columns=list(SWAPS))
    for swap, (hand_in, pay_back) in SWAPS.items():
        is_in = (leg["chain"] == hand_in[0]) & (leg["direction"] == hand_in[1])
        is_back = (leg["chain"] == pay_back[0]) & (leg["direction"] == pay_back[1])
        for _, own in leg[is_in | is_back].groupby("name"):
            out.loc[own.index, swap] = _match(own["ts_utc"].tolist(), own["usdt"].tolist(),
                                              is_in[own.index].tolist())
    return out


def _match(times: list, usdt: list[float], hand_in: list[bool]) -> list[float]:
    """Each time-sorted leg's USDT matched against the other side's still-open legs, oldest
    first, so a pay-back split into lots or aggregated over several hand-ins still matches."""
    matched = [0.0] * len(times)
    waiting: dict[bool, deque] = {True: deque(), False: deque()}
    for i, (at, left, side) in enumerate(zip(times, usdt, hand_in)):
        other = waiting[not side]
        while other and at - other[0][0] > WINDOW:
            other.popleft()
        while left > 0 and other:
            since, j, rest = other[0]
            take = min(left, rest)
            matched[i] += take
            matched[j] += take
            left -= take
            if take == rest:
                other.popleft()
            else:
                other[0] = (since, j, rest - take)
        if left > 0:
            waiting[side].append((at, i, left))
    return matched


UPBIT = "upbit"
# The counterparty table's names for each venue: MAX and MaiCoin are one company, and most of the
# Treasury's Tron lots to addresses it names MaiCoin are swept to MAX's hot wallets.
NAMES = {"max": ("max exchange", "maicoin")}
# Arkham's "BtcTurk: Kraken Deposit": BtcTurk's account at Kraken, so the USDT lands at Kraken.
OFF_BOOK = {"0x341ffe19191e542a05bf62330ed6b42a8c290f1e"}
ISSUANCE_MIN, MERGE, AFTER = 1e6, pd.Timedelta(hours=12), pd.Timedelta(hours=72)


def treasury_in(venue: str = UPBIT, swaps: bool = False) -> pd.DataFrame:
    """The Treasury's transfers into the venue less what of each pays back a hand-in on the other
    chain (whole with `swaps`: a swap still lands as USDT on that chain), Upbit's booked as Upbit
    books a deposit, another venue's at its block."""
    leg = legs()
    swap = swapped(leg)
    net = leg["usdt"] if swaps else leg["usdt"] - swap["eth_to_tron"] - swap["tron_to_eth"]
    chains = ("tron",) if venue == UPBIT else ("tron", "ethereum")
    keep = leg["name"].isin(NAMES.get(venue, (venue,))) & leg["chain"].isin(chains) \
        & (leg["direction"] == "from_treasury") \
        & ~leg["address"].isin(OFF_BOOK) & (net >= FLOOR)
    block = leg.loc[keep, "ts_utc"].dt.tz_convert(None)
    booked = block
    if venue == UPBIT:
        confirmed = block + FB.CONFIRMATIONS["usdt"] * FB.BLOCK["usdt"]
        booked = FB.booked(block, confirmed, pd.Series(True, index=block.index))
    return pd.DataFrame({"block": block, "booked": booked, "usdt": net[keep]})


def issuances(sent: pd.DataFrame) -> pd.DatetimeIndex:
    big = sent[sent["usdt"] >= ISSUANCE_MIN].sort_values("booked")
    first = big["booked"].diff().gt(MERGE).cumsum()
    return pd.DatetimeIndex(big.groupby(first)["booked"].first())


def after_issuance(index: pd.DatetimeIndex, venue: str = UPBIT, swaps: bool = False) -> pd.Series:
    """Whether each bin opens within AFTER of an issuance's booked time, at or after it."""
    at = issuances(treasury_in(venue, swaps)).unique().sort_values()
    since = pd.Series(at, index=at).reindex(index, method="ffill")
    return pd.Series((index - pd.DatetimeIndex(since)) < AFTER, index=index)
