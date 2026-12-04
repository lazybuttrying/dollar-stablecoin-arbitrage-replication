"""XRP Ledger payments across each Korean venue's edge, from
`rawdata/onchain/xrpl/payments/venue=<venue>/month=YYYY-MM/data_0.parquet`.

One row per payment, `dir` relative to the venue, `cp_name` the counterparty venue where the
cluster names it (see that folder's README).

Upbit's BTC moves that are no customer's withdrawal or deposit, from `upbit_flows`' records.

Left out: a sweep, a transaction spending a customer deposit address and no hot wallet that
takes more out of Upbit's wallets than it pays back in (other inputs are deposit addresses outside
the captures), wherever it pays; any transaction paying to or paid by a cold wallet outside
Upbit's wallets (`cold.parquet`); and, off each deposit, the part of it that never reaches a hot or cold wallet: the share of its
deposit address's next sweep that pays elsewhere, the pass-through of funds Upbit does not keep.
The cold address a deposit address doubles as is not one.

Dates, windows and the on-chain reserve: everything a table needs before it needs a price.

The other Korean venues' on-chain addresses, so a transfer between Upbit and one of them can be
told from one abroad: every address the label table gives one of VENUES, and every Bithumb
address Arkham's Upbit-Bithumb legs name, its hot wallets among them (the label table holds
mostly deposit addresses), and every XRP Ledger account whose payments the ledger's own records
name one of them (`cp_name`). Ethereum addresses lowercased."""
from __future__ import annotations

import functools

import duckdb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from core.io.rawdata import rawdata_root


def _files(venue: str) -> list:
    folder = rawdata_root() / "onchain/xrpl/payments" / f"venue={venue}"
    return sorted(folder.glob("month=*/*.parquet"))


def _month(path) -> str:
    return path.parent.name.split("=", 1)[1]


def months(venue: str) -> set[str]:
    """The UTC months on file, as YYYY-MM."""
    return {_month(f) for f in _files(venue)}


@functools.cache
def payments(venue: str) -> pd.DataFrame:
    # Only what the callers read: the hashes and addresses, as Python strings, took 7 GB per venue.
    table = pq.read_table([str(f) for f in _files(venue)], columns=["ts", "xrp", "dir", "cp_name"],
                          read_dictionary=["dir", "cp_name"])
    return table.to_pandas().sort_values("ts")


def net(venue: str, freq: str) -> pd.Series:
    """XRP leaving the venue less XRP arriving, per UTC `freq` bin, every counterparty counted (the
    exchange-wide netflow Arkham gives the other cryptos). A bin inside a month on file with no
    payment is a zero, not a gap."""
    frame = payments(venue)
    signed = frame["xrp"].where(frame["dir"] == "out", -frame["xrp"])
    net = signed.groupby(frame["ts"].dt.floor(freq).dt.tz_convert(None)).sum()
    return net.reindex(bins(venue, freq), fill_value=0.0).rename("dRsv")


def bins(venue: str, freq: str) -> pd.DatetimeIndex:
    """Every UTC `freq` bin of the months on file, tz-naive."""
    months = [pd.Period(_month(f), "M") for f in _files(venue)]
    return pd.DatetimeIndex([b for m in months for b in pd.date_range(
        m.start_time, m.end_time.floor(freq), freq=freq)])


def daily_net(venue: str) -> pd.Series:
    return net(venue, "D")


BASE = "onchain/btc/upbit_flows"


@functools.cache
def of_btc() -> tuple[frozenset[str], pd.Series]:
    """The transactions left out whole, and per deposit transaction the BTC it paid to deposit
    addresses whose next spend leaks, to take off its deposit."""
    base = rawdata_root() / BASE
    con = duckdb.connect()
    con.sql(f"create view addr as select * from read_parquet('{base}/addresses.parquet')")
    con.sql(f"""create view cold as select address from read_parquet('{base}/cold.parquet')
                where address not in (select address from addr)""")
    con.sql(f"""create table raw as select distinct txid, side, address, sat, block_height h
                from read_parquet('{base}/txs/*.parquet')""")
    con.sql("""create table per as
        select r.txid,
          sum(case when side = 'in' and a.role = 'deposit' then sat else 0 end) in_dep,
          sum(case when side = 'in' and a.role is distinct from 'deposit' then sat else 0 end) in_other,
          sum(case when side = 'in' and a.role = 'sender' then sat else 0 end) in_sender,
          sum(case when side = 'out' and (a.role = 'sender' or c.address is not null)
                   then sat else 0 end) out_kept,
          sum(case when side = 'out' and a.role = 'deposit' then sat else 0 end) out_dep,
          sum(case when side = 'out' and a.address is null and c.address is null
                   then sat else 0 end) out_else,
          bool_or(c.address is not null) touches_cold
        from raw r left join addr a using (address) left join cold c using (address) group by r.txid""")
    sweeps = con.sql("""select txid from per where touches_cold or (in_dep > 0 and in_other = 0)
                        or (in_dep > 0 and in_sender = 0 and in_dep > out_kept + out_dep)""")
    sweeps = frozenset(sweeps.df()["txid"])
    con.sql("""create table spend as select distinct txid sp, address, h sh from raw where side = 'in'
               and address in (select address from addr where role = 'deposit')""")
    con.sql("""create table recv as select txid, address, sat / 1e8 btc, h from raw where side = 'out'
               and address in (select address from addr where role = 'deposit')""")
    con.sql("""create table next_spend as select r.txid, r.address, r.btc, min(s.sh) sh
               from recv r left join spend s on s.address = r.address and s.sh >= r.h and s.sp <> r.txid
               group by all""")
    leaked = con.sql("""select n.txid, sum(n.btc * p.elsewhere) btc from next_spend n
        join spend s on s.address = n.address and s.sh = n.sh
        join (select txid, out_else / (out_kept + out_dep + out_else) elsewhere from per
              where in_dep > 0 and in_sender = 0 and out_else > 0) p on p.txid = s.sp
        group by n.txid""").df()
    return sweeps, leaked.set_index("txid")["btc"]


LISTING = {"bithumb": "2023-12-07", "upbit": "2024-06-07"}   # each venue's USDT/KRW book opens
END = "2026-08-28"                                       # where the premium panel ends
MINUTE_END = "2026-09-30"                                # where Upbit's BTC transactions end
VENUES = ("upbit", "bithumb")
INTRO = ("2017-10-24", "2026-09-25")                     # the data section's window, first to last
# The union of every crypto any of t_bridges, t_panel and t_target uses, either venue: t_bridges's
# dollar legs and its own correlation panels, t_panel's panel, t_target's own assets and its
# blank EOS column alike.
CRYPTOS = ("btc", "usdt", "xrp", "eth", "trx", "eos", "doge", "sol", "link", "avax", "shib", "sand")

# A BOUNDARY IS AN EVENT, SO BOTH SIDES OF IT ARE DROPPED: the days before carry positioning and
# the days after carry a book that has not found its level.
EVENT_SKIP = 3

ARKHAM = "onchain/balance/arkham_balance.parquet"
HYPERION = "onchain/balance/eos_hyperion.parquet"
# Read off the chains by fetcher, where Arkham has no series or a sliver (POL): Upbit's DOT and
# ADA, both venues' POL; each file's wallets and caveats are in the balance README.
CHAIN = {asset: f"onchain/balance/{asset}_balance.parquet" for asset in ("dot", "ada", "pol")}


def shift(day: str, days: int) -> str:
    return str((pd.Timestamp(day) + pd.Timedelta(days=days)).date())


def post_listing(venue: str, end: str = END) -> tuple[str, str]:
    return shift(LISTING[venue], EVENT_SKIP), end


@functools.lru_cache(maxsize=1)
def _arkham() -> pd.DataFrame:
    return pd.read_parquet(rawdata_root() / ARKHAM)


@functools.lru_cache(maxsize=64)
def _reserve_balance(asset: str, venue: str) -> pd.Series:
    """The venue's exchange-wide balance at each UTC midnight, in the asset's own units."""
    frame = _arkham()
    hit = frame[(frame["variant"] == "current") & (frame["asset"] == asset)
                & (frame["venue"] == venue)]
    if hit.empty:
        raise KeyError(f"{ARKHAM}: no current/{asset}/{venue}")
    return pd.Series(hit["balance"].to_numpy(),
                     index=pd.DatetimeIndex(hit["date"])).sort_index()


@functools.lru_cache(maxsize=64)
def reserve_net(asset: str, venue: str) -> pd.Series:
    """The venue's whole on-chain netflow over day t, OUT minus IN, in the asset's own units.

    The flow over day t is the next day's balance minus this day's, negated so that a POSITIVE
    value is crypto leaving the venue.
    """
    return _midnight_net(_reserve_balance(asset, venue))


def _midnight_net(balance: pd.Series) -> pd.Series:
    return (-(balance.diff().shift(-1))).dropna().rename("dRsv")


# XRP's flow is summed from payments, not a balance's change, so every caption on crypto_net
# says so.
XRP_NETFLOW = (r" XRP's $\Delta Reserve$ is its $\mathit{Netflow}$ instead, the XRP Ledger's own "
               r"payments across the venue's wallets, out less in: Arkham does not index the XRP "
               r"Ledger. The wallet set takes in the wallets Upbit pays out through, its relay "
               r"accounts from 2023-04 and its new wallets after its 2025 hack.")


def netflow_tag(asset: str, label: str) -> str:
    return f"{label} (Netflow)" if asset == "xrp" else label


@functools.lru_cache(maxsize=64)
def crypto_net(asset: str, venue: str) -> pd.Series:
    """`reserve_net` for any crypto, OUT minus IN over day t in its own units, from the source that
    covers it. Arkham indexes neither the XRP Ledger nor EOS: XRP is the venue's wallets'
    ledger payments, every counterparty counted, over the months on file; EOS the Hyperion
    replay's summed accounts (from 2023-03-20); DOT, ADA and POL fetcher's chain reads (from
    2022-05-01)."""
    if asset == "xrp":
        return daily_net(venue)
    if asset in ("eos", *CHAIN):
        frame = pd.read_parquet(rawdata_root() / CHAIN.get(asset, HYPERION))
        stock = frame[frame["venue"] == venue].groupby("date")["balance"].sum()
        if stock.empty and asset in CHAIN:
            raise KeyError(f"{CHAIN[asset]}: no {venue}")
        return _midnight_net(stock.set_axis(pd.DatetimeIndex(stock.index)))
    return reserve_net(asset, venue)


# Upbit's KRW-USDT fee discounts, 5 bp cut to 1 bp or to 0, KST: 2024-08-30 13:00 .. 2025-02-28
# 13:00 at 1 bp (notice 4484), 2025-08-22 19:00 .. 11-29 19:00 at 1 bp (5445), 2026-07-26 09:00 ..
# 08-30 23:59 free (6413). No other KRW book of the cryptos here had one in 2022-2026
# (rawdata/events/fees/NOTES.md). Each window keeps only the UTC days it covers in full. Bithumb
# made USDT/KRW free over most of the first (2024-10-01 .. 2025-02-14 but for 11-18 .. 11-22), so
# it is no control there.
FEE_DISCOUNTS = (("2024-08-31", "2025-02-27"),
                 ("2025-08-23", "2025-11-28"),
                 ("2026-07-26", "2026-08-29"))


KOREAN_VENUES = ("bithumb", "coinone", "korbit", "gopax")
LABELS = "onchain/labels/corridor_address_labels.parquet"
KOREAN_ARKHAM = "onchain/transfers/arkham"


def _norm(address: pd.Series) -> pd.Series:
    address = address.astype(str)
    return address.where(~address.str.startswith("0x"), address.str.lower())


def _korean_arkham() -> set[str]:
    found = set()
    root = rawdata_root() / KOREAN_ARKHAM
    for side, leg in (("from", "from=bithumb/to=upbit"), ("to", "from=upbit/to=bithumb")):
        for path in root.glob(f"asset=*/{leg}/window=*/data_0.parquet"):
            frame = pd.read_parquet(path)
            if f"{side}_address" in frame:
                found |= set(_norm(frame[f"{side}_address"]))
            elif side == "to":
                # A UTXO leg holds every output of its transactions; the flag marks Bithumb's own.
                found |= set(_norm(frame.loc[frame["is_bithumb"], "output_address"]))
            else:
                # A UTXO leg's inputs come '|'-joined in one string.
                inputs = frame["from_addresses"].dropna().astype(str).str.split("|").explode()
                found |= set(_norm(inputs[inputs != ""]))
    return found


def shares(txid: pd.Series, party: pd.Series, got: pd.Series) -> pd.DataFrame:
    """Per transaction, `out`: the share of what its outside parties got (`got` > 0) that these
    venues got, and `in`: of what they sent."""
    korean = party.isin(addresses()).to_numpy()
    got = got.to_numpy(float)
    frame = pd.DataFrame({"txid": txid.to_numpy(), "got": got.clip(min=0), "sent": (-got).clip(min=0)})
    frame["kr_got"] = frame["got"].where(korean, 0.0)
    frame["kr_sent"] = frame["sent"].where(korean, 0.0)
    total = frame.groupby("txid").sum()
    return pd.DataFrame({"out": total["kr_got"] / total["got"],
                         "in": total["kr_sent"] / total["sent"]}).fillna(0.0)


def share_of(share: pd.DataFrame, txid: pd.Series, out: pd.Series) -> np.ndarray:
    """Each transfer's domestic share: its transaction's `out` share when `out` > 0, else `in`."""
    found = share.reindex(txid.to_numpy()).fillna(0.0)
    return np.where(out.to_numpy() > 0, found["out"].to_numpy(), found["in"].to_numpy())


@functools.cache
def addresses() -> frozenset[str]:
    labels = pd.read_parquet(rawdata_root() / LABELS, columns=["address", "entity"])
    mine = labels["entity"].astype(str).str.lower().isin(KOREAN_VENUES)
    return frozenset(set(_norm(labels.loc[mine, "address"])) | _korean_arkham() | _xrpl())


def _xrpl() -> set[str]:
    """The XRP Ledger accounts its payments with Upbit name one of VENUES (`cp_name`)."""
    files = [str(f) for f in _files("upbit")]
    names = ", ".join(f"'{v}'" for v in KOREAN_VENUES)
    found = duckdb.sql(f"""select distinct counterparty from read_parquet({files})
                           where cp_name in ({names})""").df()["counterparty"]
    return set(found.dropna())
