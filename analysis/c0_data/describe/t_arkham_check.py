"""Each flow's daily net at an exchange's wallets as booked here against the day's change in
Arkham's balance of the exchange: the days compared, their correlation, and the gap as a share of
the flow. Panel A, Upbit's cryptos: BTC as fetched from the lake and as cleaned, the others as
cleaned. Panel B, each exchange's USDT, Table A2's exchanges: every transfer of its wallets on the
chains read, Tether Treasury's included, against Arkham's level on every chain and USDT token
(`abroad.inflow`, `abroad.anchor`, as Table A2's gap), over the days its transfers span.

-> output/tables/c0_data/describe/t_arkham_check
"""
import pandas as pd

from analysis.c0_data.describe.t_usdt_chains import venues
from analysis.c3_border.close.t_target_legs_dollar_netside import NAMES
from core.io import abroad, flows_binned as fb, rawdata
from core.io.rawdata import group_of, rawdata_root
from core.render import tex

START, END = "2024-06-10", "2026-09-28"
FIRST_DAY = {"sol": "2025-06-01"}
# (row, crypto, cleaned)
ROWS = (("BTC, as fetched", "btc", False), ("BTC, cleaned", "btc", True),
        ("ETH", "eth", True), ("SOL", "sol", True), ("DOGE", "doge", True))
COLUMNS = ("Days", "Correlation", "Mean absolute gap (% of flow)", "Cumulative gap (% of flow)")


def arkham(crypto: str) -> pd.Series:
    """The day's change in Arkham's Upbit balance: it stamps a balance at the day's open, so the
    next stamp less this one."""
    book = pd.read_parquet(rawdata_root() / "onchain/balance/arkham_balance.parquet")
    book = book[(book["variant"] == "current") & (book["asset"] == crypto) & (book["venue"] == "upbit")]
    balance = book.set_index(pd.to_datetime(book["date"]).dt.tz_localize(None))["balance"].sort_index()
    return (balance.shift(-1) - balance).dropna()


def fetched(crypto: str) -> pd.DataFrame:
    return rawdata.sql(f"select timezone('UTC', block_ts) ts, qty from lake.transfers "
                    f"where crypto = '{crypto}'").df().rename(columns={"ts": "ts_adj"})


def stats(ours: pd.Series, gross: pd.Series, theirs: pd.Series) -> dict[str, str]:
    """The daily net inflow `ours` and gross flow `gross` against Arkham's daily change `theirs`,
    on `theirs`' days, a day without a transfer a zero."""
    ours = ours.reindex(theirs.index, fill_value=0.0)
    flow = gross.reindex(theirs.index, fill_value=0.0)
    gap = ours - theirs
    return {"Days": f"{len(theirs):,}",
            "Correlation": f"{ours.corr(theirs):.3f}",
            COLUMNS[2]: f"{100 * gap.abs().mean() / flow.mean():.1f}",
            COLUMNS[3]: f"{100 * abs(gap.sum()) / flow.sum():.1f}"}


def compare(tx: pd.DataFrame, crypto: str) -> dict[str, str]:
    """`tx`' daily in less out, per UTC day of its booking, against Arkham's Upbit balance."""
    day = tx["ts_adj"].dt.floor("D")
    days = pd.date_range(FIRST_DAY.get(crypto, START), END)
    return stats((-tx["qty"]).groupby(day).sum(), tx["qty"].abs().groupby(day).sum(),
                 arkham(crypto).reindex(days).dropna())


def usdt(venue: str) -> dict[str, str]:
    """The venue's USDT in less out per UTC day against Arkham's level of the venue, over the days
    of [START, END] its transfers span."""
    flow = abroad.inflow(venue)
    day = flow.index.floor("D")
    level = abroad.anchor(venue).asfreq("D")
    change = (level.shift(-1) - level).dropna()
    lo, hi = max(pd.Timestamp(START), day.min()), min(pd.Timestamp(END), day.max())
    return stats(flow.groupby(day).sum(), flow.abs().groupby(day).sum(), change.loc[lo:hi])


def frame(rows: dict[str, dict[str, str]]) -> pd.DataFrame:
    return pd.DataFrame(rows).T[list(COLUMNS)]


if __name__ == "__main__":
    upbit = {name: compare(fb.transfers(crypto) if cleaned else fetched(crypto), crypto)
             for name, crypto, cleaned in ROWS}
    exchanges = {NAMES[venue]: usdt(venue) for venue in venues()}
    tex.write_tabular([("Panel A. Upbit, by crypto", frame(upbit)),
                       ("Panel B. USDT, by exchange", frame(exchanges))],
                      "t_arkham_check", group=group_of(__file__), header_once=True)
