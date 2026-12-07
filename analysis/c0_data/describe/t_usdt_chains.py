"""Each exchange's USDT by chain, ranked: its wallets' transfers in and out on every chain they were
pulled on (`venue_usdt.VENUES`, Upbit's Tron and Ethereum), each of MIN_USD or more and the Tether
Treasury's left out, over the exchange table's window, the three ranked being those its NetIn reads (a
venue whose ranking leaves VENUES' first TOP raises); then the gap of the wallets' daily net inflow,
every transfer and the Treasury's in, to the daily change in Arkham's level on every chain: the whole
exchange's (`abroad.anchor`) and the EVM wallets' own (`wallet_anchor`). Panel A names the
ranked chains, Panel B gives each its share and the deposit confirmations NetIn times each deposit by:
Upbit's as `flows_binned` counts them, the others' `venue_usdt.confirmations`, a dagger where the
exchange publishes none and the chain's published median stands in, each count linking its page.

-> output/tables/c0_data/describe/t_usdt_chains_slide
"""
import pandas as pd

from analysis.c3_border.close.t_target_legs_dollar_netside import NAMES, WINDOW
from analysis.c3_border.close.t_target_legs_dollar_netside_exchange import books
from core.io import abroad, flows_binned, venue_usdt
from core.io.corridors import MIN_USD
from core.io.fiat import BOOKS
from core.io.rawdata import group_of
from core.render import tex

UPBIT_CHAINS = ("tron", "ethereum")
CHAINS = {"tron": "Tron", "ethereum": "Ethereum", "bsc": "BNB Chain", "avalanche": "Avalanche",
          "arbitrum_one": "Arbitrum", "polygon": "Polygon", "solana": "Solana"}
# Their wallets are Arkham's own labels, so Arkham's level of the exchange is theirs; no address page
# of theirs was captured.
ENTITY = ("upbit", "bithumb")
RANKS = ("1st", "2nd", "3rd")
GAP = "Gap to Arkham, %"
DOT = r" \(\cdot\) "
PANELS = ("Panel A. Network", f"Panel B. Transfers in and out, %{DOT}deposit confirmations, blocks")
# The pages printing the exchange's counts on every chain of `venue_usdt.CONFIRMATIONS`, read
# 2026-11-16; Indodax's and VALR's in Wayback copies, Indodax's BNB Chain count on a page of its own,
# as BtcTurk's Tron count in a Wayback copy of its 2021 article, and each of Kraken's `venue_usdt.DATED`
# Ethereum counts in the copy first printing it (2026-12-07). Upbit's Ethereum count is printed in
# its help article's deposit screenshot; its Tron count on no page, read from its keyed API
# (2026-10-21) alone.
KRAKEN = ("https://web.archive.org/web/{}/https://support.kraken.com/hc/en-us/articles/"
          "203325283-Cryptocurrency-deposit-processing-times")
PAGES = {
    "btcturk": "https://btc-helpdesk.infoset.app/kriptobilgibankasi/en/articles/"
               "502-i-have-transferred-a-cryptocurrency-when-will-the-transfer-be-credited-to-my-account",
    "max": "https://max-api.maicoin.com/api/v3/currencies",
    "bitso": "https://bitso.com/mx/fees/transactions",
    "coinbase": "https://api.exchange.coinbase.com/currencies/USDT",
    "coinsph": "https://support.coins.ph/hc/en-us/articles/203165130",
    "hashkey": "https://api-pro.hashkey.com/api/v1/exchangeInfo",
    "indodax": "https://web.archive.org/web/20240226112108/https://indodax.com/academy/"
               "7-aset-kripto-dengan-transaksi-tercepat-di-market-indodax/",
    "bitkub": "https://www.bitkub.com/en/fee/cryptocurrency",
    "coindcx": "https://api.coindcx.com/api/v1/currencies",
    "kraken": "https://support.kraken.com/articles/203325283-cryptocurrency-deposit-processing-times",
    "valr": "https://web.archive.org/web/20220928132751/https://support.valr.com/hc/en-us/articles/"
            "360029561452-How-do-I-deposit-cryptocurrencies-on-VALR-"}
# Each count's page, one for each of a DATED count's in its order.
SOURCES = {pair: (PAGES[pair[0]],) for pair in venue_usdt.CONFIRMATIONS} | {
    ("indodax", "bsc"): ("https://web.archive.org/web/20251113232952/"
                         "https://blog.indodax.com/indodax-support-bep20/",),
    ("btcturk", "tron"): ("https://web.archive.org/web/20210622035758/https://bilgibankasi.pro.btcturk.com/"
                          "hc/en-us/articles/360013453117-I-have-transferred-a-cryptocurrency-"
                          "When-will-the-transfer-be-credited-to-my-account-",),
    ("kraken", "ethereum"): (KRAKEN.format("20250115013843"), KRAKEN.format("20250122231325")),
    ("upbit", "ethereum"): ("https://support.upbit.com/hc/ko/articles/34752775385369",),
    ("upbit", "tron"): (None,)}


def venues() -> tuple[str, ...]:
    """The exchange table's exchanges in its column order, each once."""
    return tuple(dict.fromkeys(BOOKS[book].venue for book in books()))


def read_chains(venue: str) -> tuple[str, ...]:
    return UPBIT_CHAINS if venue == "upbit" else venue_usdt.VENUES[venue]


def flows(venue: str) -> pd.Series:
    """USDT in plus out per chain pulled, the transfers the venue's NetIn sums on its first TOP."""
    lo, hi = WINDOW
    tx = flows_binned.transfers("usdt") if venue == "upbit" else venue_usdt.transfers(venue)
    tx = tx[(tx["ts"] >= lo) & (tx["ts"] < hi) & (tx["qty"].abs() >= MIN_USD)]
    return tx["qty"].abs().groupby(tx["chain"]).sum().reindex(read_chains(venue), fill_value=0.0)


def gap(venue: str, level: pd.Series, flow: pd.Series) -> str:
    """The wallets' net inflow per UTC day less Arkham's change over it, summed in absolute value,
    in % of the inflow's: Arkham stamps each day's opening level, so the next stamp less this one."""
    lo, hi = WINDOW
    level = level.asfreq("D")
    change = (level.shift(-1) - level).loc[lo:hi - pd.Timedelta("1D")].dropna()
    ours = flow.groupby(flow.index.floor("D")).sum().reindex(change.index, fill_value=0.0)
    return f"{100 * (ours - change).abs().sum() / ours.abs().sum():.1f}"


def reserve_gap(venue: str) -> str:
    """Every chain read against Arkham's level of the whole exchange; a move between two wallets
    the flows read is no transfer of theirs."""
    return gap(venue, abroad.anchor(venue), abroad.inflow(venue))


def wallet_gap(venue: str) -> str:
    """The EVM wallets on the chains read against Arkham's level of the same wallets on every chain;
    ENTITY's reserve gap answers for theirs."""
    if venue in ENTITY:
        return "--"
    return gap(venue, abroad.wallet_anchor(venue), abroad.inflow(venue, abroad.EVM))


def top_shares(per_chain: pd.Series) -> pd.Series:
    """The top three chains' shares of the total in %; a share that rounds to 0.0 is no rank."""
    share = (100 * per_chain / per_chain.sum()).sort_values(ascending=False, kind="stable")
    return share.head(len(RANKS))[lambda s: s >= 0.05]


def padded(cells: list[str]) -> list[str]:
    return cells + ["--"] * (len(RANKS) - len(cells))


def rest(per_chain: pd.Series) -> str:
    """The share in % of the chains below the third, "--" where none is."""
    below = per_chain.sort_values(ascending=False, kind="stable").iloc[len(RANKS):]
    return f"{100 * below.sum() / per_chain.sum():.1f}" if len(below) else "--"


def confirmation(venue: str, chain: str) -> str:
    """The count linking the page that prints it, a dated count's each and in order, slashed; no $
    in the cell, or tex leaves the URL unescaped."""
    if venue == "upbit":
        counts = [str(flows_binned.CONFIRMATIONS[flows_binned.USDT_CHAINS[chain]])]
    elif (venue, chain) not in venue_usdt.CONFIRMATIONS | venue_usdt.DATED:
        return rf"{venue_usdt.confirmations(venue, chain).iloc[0]:g}\(^{{\dagger}}\)"
    else:
        counts = [f"{count:g}" for count in venue_usdt.confirmations(venue, chain)]
    return "/".join(rf"\srclink{{{url}}}{{{count}}}" if url else count
                    for url, count in zip(SOURCES[(venue, chain)], counts, strict=True))


def rows(venue: str) -> tuple[list[str], list[str]]:
    """The venue's Panel A row and Panel B row, on one set of columns."""
    moved = flows(venue)
    top = moved.sort_values(ascending=False, kind="stable").index[:len(RANKS)]
    if venue != "upbit" and set(top) != set(venue_usdt.VENUES[venue][:venue_usdt.TOP]):
        raise ValueError(f"{venue}'s top chains {list(top)} are not venue_usdt.VENUES' first {venue_usdt.TOP}")
    shares = top_shares(moved)
    network = [str(len(read_chains(venue))), *padded([CHAINS[chain] for chain in shares.index]), "",
               reserve_gap(venue), wallet_gap(venue)]
    counts = ["", *padded([f"{value:.1f}{DOT}{confirmation(venue, chain)}" for chain, value in shares.items()]),
              rest(moved), "", ""]
    return network, counts


def table() -> list[tuple[str, pd.DataFrame]]:
    columns = pd.MultiIndex.from_tuples([("", "Chains"), *[("", rank) for rank in RANKS], ("", "Rest"),
                                         (GAP, "Reserve"), (GAP, "Wallets")])
    both = {NAMES[venue]: rows(venue) for venue in venues()}
    return [(title, pd.DataFrame({name: pair[i] for name, pair in both.items()}, index=columns).T)
            for i, title in enumerate(PANELS)]


if __name__ == "__main__":
    tex.write_tabular(table(), "t_usdt_chains_slide", group=group_of(__file__), header_once=True)
