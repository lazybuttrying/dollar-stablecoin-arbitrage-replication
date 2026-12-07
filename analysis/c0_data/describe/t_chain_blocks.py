"""Each chain the exchanges' NetIn reads abroad: how many exchanges read it, their deposit
confirmations, the chain's block interval and so how long after its own block a deposit enters
NetIn, all read from core.io.venue_usdt so the table is the timing the analysis uses. Tron's and
Ethereum's blocks are `venue_usdt.BLOCK`'s fixed spacing; the others' are measured each UTC day on the
venues' transfers there, given as the median day and the range over the exchange table's window.

-> output/tables/c0_data/describe/t_chain_blocks_slide
"""
import pandas as pd

from analysis.c0_data.describe.t_usdt_chains import CHAINS, venues
from analysis.c3_border.close.t_target_legs_dollar_netside import WINDOW
from core.io import venue_usdt
from core.io.rawdata import group_of
from core.render import tex

INTERVAL = "Block interval, s"


def readers() -> dict[str, list[str]]:
    """Each chain's exchanges whose NetIn reads it, in CHAINS' order; Upbit's timing is t_timing's."""
    read = [venue for venue in venues() if venue != "upbit"]
    return {chain: [venue for venue in read if chain in venue_usdt.nin_chains(venue)]
            for chain in CHAINS if any(chain in venue_usdt.nin_chains(venue) for venue in read)}


def daily(chain: str) -> pd.Series | None:
    """The chain's time per block each UTC day over the exchange tables' window, None where it is fixed."""
    if chain in venue_usdt.BLOCK:
        return None
    lo, hi = (t.tz_localize("UTC") for t in WINDOW)
    days = venue_usdt._block_time(chain)
    return days[(days.index >= lo) & (days.index < hi)]


def _span(values: list[float], fmt: str) -> str:
    lo, hi = min(values), max(values)
    return format(lo, fmt) if format(lo, fmt) == format(hi, fmt) else f"{lo:{fmt}} -- {hi:{fmt}}"


def row(chain: str, venues_: list[str]) -> dict[tuple[str, str], str]:
    days = daily(chain)
    block = venue_usdt.BLOCK[chain] if days is None else days.median()
    counts = [count for venue in venues_ for count in venue_usdt.confirmations(venue, chain)]
    enters = [(n * block + venue_usdt.FB.DEPOSIT_LAG).total_seconds() / 60 for n in counts]
    seconds = days.dt.total_seconds() if days is not None else None
    return {("", "Exchanges"): str(len(venues_)),
            ("", "Confirmations"): _span(counts, "g"),
            (INTERVAL, "Median"): f"{block.total_seconds():.3g}",
            (INTERVAL, "Daily range"): "--" if seconds is None else _span([seconds.min(), seconds.max()], ".3g"),
            ("", "Deposit enters, min"): _span(enters, ".3g")}


def table() -> pd.DataFrame:
    rows = {CHAINS[chain]: row(chain, venues_) for chain, venues_ in readers().items()}
    out = pd.DataFrame(rows).T
    out.columns = pd.MultiIndex.from_tuples(out.columns)
    return out


if __name__ == "__main__":
    tex.write_tabular([("", table())], "t_chain_blocks_slide", group=group_of(__file__))
