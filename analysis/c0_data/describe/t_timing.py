"""When each crypto's Upbit transfer enters the flows: Upbit's deposit confirmations, the chain's
block interval, and so how long after its own block a deposit enters the flows, a withdrawal entering
at its block, all read from core.io.flows_binned so the table is the timing the analysis uses.

-> output/tables/c0_data/describe/t_timing_slide
"""
import pandas as pd

from core.io import flows_binned as fb
from core.io.rawdata import group_of
from core.render import tex

# Each row's name and the chain whose confirmations and blocks time it: USDT on Ethereum waits for
# Ethereum's, as flows_binned books it.
ROWS = (("BTC", "btc"), ("ETH", "eth"), ("USDT (Tron)", "usdt"), ("USDT (Ethereum)", "eth"),
        ("XRP", "xrp"), ("DOGE", "doge"), ("SOL", "sol"))


def _span(t: pd.Timedelta) -> str:
    seconds = t.total_seconds()
    return f"{seconds:g} s" if seconds < 60 else f"{seconds / 60:.3g} min"


def table() -> pd.DataFrame:
    rows = {}
    for name, crypto in ROWS:
        n = fb.CONFIRMATIONS[crypto]
        # The irregular chains' confirming blocks are read at their own timestamps, the others' at
        # the average.
        on_top = "next block's" if n == 1 else f"{n}th block on top's"
        deposit = (f"{on_top} time $+$ {_span(fb.DEPOSIT_LAG)}" if crypto in fb.CLOCKS else
                   f"block time $+$ {_span(n * fb.BLOCK[crypto] + fb.DEPOSIT_LAG)}")
        rows[name] = {"Upbit confirmations": str(n),
                      "Block interval": _span(fb.BLOCK[crypto]),
                      "Deposit enters": deposit}
    return pd.DataFrame(rows).T


if __name__ == "__main__":
    tex.write_tabular([("", table())], "t_timing_slide", group=group_of(__file__))
