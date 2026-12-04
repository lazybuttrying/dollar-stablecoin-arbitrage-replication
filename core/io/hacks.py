"""Upbit's two hacks and Bithumb's of 2019: when the venue was hit, when every rail stopped, when
the carrier reopened, when each crypto's own rail reopened, all in UTC and from each venue's own
notices. Every venue event, Bithumb's 2026 payout error included, keeps both of its first two
times in `incidents()`: the hit, and the venue-wide halt that followed (none in 2026).

Upbit's 2019 is read from `rawdata/events/wallet-status/upbit/rails_2019.csv` (notices
1084-1130), Bithumb's from `.../bithumb/rails_2019.csv` (notices 1640036-1640258); Upbit's 2025
is v8's timetable (notices 5798-5829). Later suspensions of a single crypto are not modelled: a
crypto's rail counts as open from its reopening on.

Each venue's own notices of a single crypto's deposits or withdrawals stopping and resuming, from
`rawdata/events/wallet-status/{venue}/notices.parquet` (Bithumb's board from 2020-03-20, Upbit's
from 2017-12). A delay notice stops nothing and a cancelled notice never ran, so neither counts,
unless `delays` keeps the delays: a delay queues withdrawals the venue's wallet cannot yet send.
A stop whose resumption the notices do not date counts for its own day alone."""
from __future__ import annotations

import functools
from typing import NamedTuple

import numpy as np
import pandas as pd

from core.io.rawdata import KST, rawdata_root, utc


TIMETABLE_2019 = "events/wallet-status/{venue}/rails_2019.csv"
WEEK = pd.Timedelta(days=7)


class Hack(NamedTuple):
    year: int
    hit: pd.Timestamp                     # the venue is hit: the theft found or the error made
    halt: pd.Timestamp                    # every deposit and withdrawal stops
    carrier: tuple[str, ...]              # the cryptos that reopen first
    reopen: dict[str, pd.Timestamp]       # each crypto's own rail, carriers included
    early_halt: dict[str, pd.Timestamp]   # a crypto that stopped before the venue-wide halt
    stolen: str                           # the crypto whose network was drained


def _read_2019(venue: str, carrier: tuple[str, ...], stolen: str) -> Hack:
    frame = pd.read_csv(rawdata_root() / TIMETABLE_2019.format(venue=venue))
    hit = utc(frame.loc[frame["kind"] == "hack", "start_kst"].item())
    halt = utc(frame.loc[frame["kind"] == "halt", "start_kst"].item())
    opens = frame[frame["kind"] == "reopen"]
    reopen = {t.lower(): utc(s) for t, s in zip(opens["ticker"], opens["start_kst"])}
    return Hack(2019, hit, halt, carrier, reopen, {}, stolen)


@functools.cache
def _hack_2019() -> Hack:
    return _read_2019("upbit", ("btc",), "eth")


@functools.cache
def bithumb_2019() -> Hack:
    """Bithumb's hack of 29 March 2019 (EOS and XRP taken from a hot wallet)."""
    return _read_2019("bithumb", ("btc", "eth"), "eos")


_REOPEN_2025 = {
    "2025-11-28 23:45": ("btc", "eth", "xrp", "trx"),      # notice 5804, with USDT
    "2025-11-30 14:00": ("bch", "etc"),                    # 5805
    "2025-12-01 13:00": ("link", "shib", "sand"),          # 5806
    "2025-12-02 15:00": ("ada", "avax", "dot"),            # 5818
    "2025-12-03 23:00": ("doge",),                         # 5825
    "2025-12-04 20:00": ("sol",),                          # 5827
    "2025-12-05 17:00": ("algo", "stx"),                   # 5829
}


# Each reopening notice went up before the reopening it names (titles.parquet's
# first_listed_at_utc), 19 minutes for the carrier, 19 hours for LINK, SHIB and SAND.
_NOTICED_2025 = {
    "2025-11-28 23:45": "2025-11-28 23:26",
    "2025-11-30 14:00": "2025-11-30 10:06",
    "2025-12-01 13:00": "2025-11-30 18:00",
    "2025-12-02 15:00": "2025-12-02 12:00",
    "2025-12-03 23:00": "2025-12-03 21:56",
    "2025-12-04 20:00": "2025-12-04 19:29",
    "2025-12-05 17:00": "2025-12-05 15:34",
}


def noticed_2025() -> dict[str, pd.Timestamp]:
    """When the notice of each crypto's 2025 reopening was posted, USDT with the carrier."""
    posted = {c: utc(_NOTICED_2025[kst]) for kst, cryptos in _REOPEN_2025.items() for c in cryptos}
    return posted | {"usdt": posted["btc"]}


@functools.cache
def _hack_2025() -> Hack:
    reopen = {c: utc(kst) for kst, cryptos in _REOPEN_2025.items() for c in cryptos}
    # Notice 5800: the abnormal withdrawal happened at 04:42 KST; 5798: Solana-network assets
    # stop at 05:27, before the venue-wide stop (5799).
    return Hack(2025, utc("2025-11-27 04:42"), utc("2025-11-27 08:55"),
                ("btc", "eth", "xrp", "trx", "usdt"), reopen, {"sol": utc("2025-11-27 05:27")},
                "sol")


def hacks() -> tuple[Hack, Hack]:
    return _hack_2019(), _hack_2025()


def carrier_open(hack: Hack) -> pd.Timestamp:
    return min(hack.reopen[c] for c in hack.carrier if c in hack.reopen)


def own_halt(hack: Hack, crypto: str) -> pd.Timestamp:
    """When `crypto`'s own rail stopped: before the venue-wide halt for a crypto that stopped early."""
    return hack.early_halt.get(crypto, hack.halt)


def phases(hack: Hack) -> dict[str, tuple[pd.Timestamp, pd.Timestamp]]:
    """The week before the halt, the halt to the carrier's reopening, and the week after it."""
    carrier = carrier_open(hack)
    return {"Pre": (hack.halt - WEEK, hack.halt), "AllSuspended": (hack.halt, carrier),
            "CarrierResumed": (carrier, carrier + WEEK)}


def edges(hack: Hack, before: pd.Timedelta, after: pd.Timedelta) -> dict[str, pd.Timestamp]:
    """`before` the hit, the hit, the halt, the carrier's reopening, the stolen crypto's, and
    `after` the hit: consecutive edges split the window into its flow phases."""
    return {"pre": hack.hit - before, "hit": hack.hit, "halt": hack.halt,
            "carrier": carrier_open(hack), f"{hack.stolen}_reopen": hack.reopen[hack.stolen],
            "end": hack.hit + after}


class Incident(NamedTuple):
    venue: str
    hit: pd.Timestamp                     # UTC; the theft found or the error made
    halt: pd.Timestamp | None             # UTC; every rail on the venue stops, if it did
    notices: str                          # where the two times are read


@functools.cache
def incidents() -> tuple[Incident, ...]:
    """Every venue event the tables read, oldest first, with its hit and its venue-wide halt."""
    bithumb, (upbit_2019, upbit_2025) = bithumb_2019(), hacks()
    return (
        Incident("bithumb", bithumb.hit, bithumb.halt, "1640037 (hit), 1640036 (halt)"),
        Incident("upbit", upbit_2019.hit, upbit_2019.halt, "1085 (hit), 1084 (halt)"),
        Incident("upbit", upbit_2025.hit, upbit_2025.halt, "5800 (hit), 5799 (halt)"),
        # 1651924: 620,000 BTC credited in error at 19:00; only the 695 accounts were blocked
        # (19:35-19:40), no venue-wide stop.
        Incident("bithumb", utc("2026-02-06 19:00"), None, "1651924"),
    )


BITHUMB_2026_BLOCKED = pd.Timestamp("2026-02-06 19:35", tz=KST)   # notice 1651924's 695 accounts


NOTICES = "events/wallet-status/{venue}/notices.parquet"
RESUME = {"bithumb": "resume_utc", "upbit": "resume_announced_utc"}


@functools.cache
def _notices(venue: str, delays: bool = False) -> pd.DataFrame:
    frame = pd.read_parquet(rawdata_root() / NOTICES.format(venue=venue))
    frame = frame[(delays | ~frame["is_delay"]) & ~frame["is_cancelled"]
                  & frame["stop_start_utc"].notna()]
    return pd.DataFrame({"ticker": frame["ticker"].str.upper(),
                         "start": frame["stop_start_utc"],
                         "end": frame[RESUME[venue]].fillna(frame["stop_start_utc"])})


def windows(crypto: str, venue: str, delays: bool = False) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Each notice's UTC stop and resumption for the crypto's rail."""
    rows = _notices(venue, delays)
    rows = rows[rows["ticker"] == crypto.upper()]
    return [(s, max(s, e)) for s, e in zip(rows["start"], rows["end"])]


def open_hours(crypto: str, venue: str, hours: pd.DatetimeIndex) -> np.ndarray:
    """False for an hour any minute of which a notice stood the crypto's rail stopped."""
    open_ = np.ones(len(hours), dtype=bool)
    for start, end in windows(crypto, venue):
        open_ &= ~((hours + pd.Timedelta(hours=1) > start) & (hours < end))
    return open_


def stops(crypto: str, venue: str) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Each notice's first and last UTC day any hour of which the crypto's rail stood stopped."""
    return [(s.floor("D").tz_convert(None), e.floor("D").tz_convert(None))
            for s, e in windows(crypto, venue)]


def suspended_days(crypto: str, venue: str) -> pd.DatetimeIndex:
    """The UTC days any hour of which the crypto's rail at the venue stood stopped."""
    days = [pd.date_range(lo, hi, freq="D") for lo, hi in stops(crypto, venue)]
    if not days:
        return pd.DatetimeIndex([])
    return days[0].append(days[1:]).unique()
