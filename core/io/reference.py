"""The Heritage Foundation's Index of Economic Freedom, the 2017 to 2026 editions (2016 to 2025 data):
2024 to 2026 as published at static.heritage.org/index/data/<edition>/<edition>_indexofeconomicfreedom_data.xlsx,
2017 to 2023 as the Wayback Machine holds heritage.org/index/excel/<edition>/index<edition>_data.xls
(.xlsx for 2023; heritage.org refuses scripts), each .xls kept beside the xlsx it was converted to.

Which exchanges list a bitcoin or USDT book in each fiat: CoinGecko's coin tickers with the coin as
the base and a fiat as the quote, as fetcher's exchange.listings stored them on SNAPSHOT; and which of
them a non-resident of the fiat's country may use, as FOREIGN reads each exchange's own pages.

Each country's bank remittance cap as a 0/1 dummy, from a hand-collected research file that must
follow slides_dollar's outflow limits table. The file also records the day a cap began or ended
(`cap_change`) and `usdt_limit` (the stablecoin rules' Panel A), which nothing reads; `note` holds each
country's rules.

How a Tether Treasury receiver is named: the hand-read label, Tronscan's tag, else the exchange
holding most of its sampled volume."""
from __future__ import annotations

import pandas as pd

from core.io.rawdata import rawdata_root


HERITAGE = "cap_ctrl/heritage/{edition}_indexofeconomicfreedom_data.xlsx"
EDITIONS = range(2017, 2027)
# Each edition's header row and country column: from 2024 the sheet's first row labels the component
# block; before, the names sit on its first row, padded with spaces.
LAYOUT = {edition: (1, "Country") if edition >= 2024 else (0, "Country Name") for edition in EDITIONS}
# The other editions' names where the 2026 edition's differ.
RENAMED = {"Korea, South": "South Korea", "Korea, North": "North Korea", "Slovak Republic": "Slovakia",
           "The Philippines": "Philippines", "Türkiye": "Turkey"}
EURO = "Euro area"
# The editions before 2024 head it "<edition> Score".
OVERALL = "Overall Score"
# Capital control reads Investment Freedom alone: Trade Freedom scores tariffs and Financial Freedom
# banking, which put Thailand's and Mexico's open remittances with Korea's capped ones; Overall Score
# averages in rule of law and fiscal health, where Taiwan and Korea rank with Australia.
INVESTMENT = "Investment Freedom"
# Members in 2025, the 2026 edition's data year; Bulgaria joined on 2026-01-01.
EURO_AREA = ("Austria", "Belgium", "Croatia", "Cyprus", "Estonia", "Finland", "France", "Germany",
             "Greece", "Ireland", "Italy", "Latvia", "Lithuania", "Luxembourg", "Malta", "Netherlands",
             "Portugal", "Slovakia", "Slovenia", "Spain")
JOINED = {"Croatia": 2023}


def heritage(column: str, edition: int) -> pd.Series:
    """Each country's `column` score, 0 to 100 and higher the freer, by the 2026 edition's name."""
    header, country = LAYOUT[edition]
    frame = pd.read_excel(rawdata_root() / HERITAGE.format(edition=edition), header=header)
    frame.columns = frame.columns.str.strip()
    frame = frame.rename(columns={f"{edition} Score": OVERALL})
    names = frame[country].str.strip().replace(RENAMED)
    return pd.Series(frame[column].astype(float).to_numpy(), index=names, name=column)


def with_euro_area(scores: pd.Series, edition: int) -> pd.Series:
    """`scores` by country with the median of the euro area's members in the edition's data year
    beside them, as EURO."""
    members = [m for m in EURO_AREA if JOINED.get(m, 0) <= edition - 1]
    return pd.concat([scores, pd.Series({EURO: scores[members].median()})])


def capital_control(edition: int) -> pd.Series:
    """1 - Investment Freedom / 100 by country, EURO beside them: 0 is the freest."""
    return 1 - with_euro_area(heritage(INVESTMENT, edition), edition) / 100


def mean_capital_control(editions: tuple[int, ...]) -> pd.Series:
    """capital_control averaged over `editions`, a country out unless every edition scores it."""
    return pd.concat([capital_control(e) for e in editions], axis=1).mean(axis=1, skipna=False).dropna()


TICKERS = "price/fiat_venues/coingecko_tickers.parquet"
# Per (currency, exchange_id): whether a resident of another country may open an account and deposit
# and withdraw the fiat itself: "o" from anywhere but a short exclusion list, "△" only from listed
# countries or regions (the EEA for SEPA euros), "x" only the fiat's own residents, "?" unread; name,
# url (the page that says so) and note, read 2026-11-17.
FOREIGN = "cap_ctrl/foreign_access.csv"
OPEN = "o"
SNAPSHOT = pd.Timestamp("2026-11-16").date()
COINS = {"bitcoin": "BTC", "tether": "USDT"}
# A book under 1% of its fiat's volume is listed but barely traded (Upbit Indonesia's BTC/IDR, $24 that
# day); 1% is the floor the EUR venue-share figure keeps its books by.
MIN_SHARE = 0.01
# (target, exchange_id) CoinGecko lists for a book another exchange_id already holds: Binance's IDR
# books are Tokocrypto's on one matching engine, their last 500 USDT/IDR trades the same ids, prices,
# sizes and times on both APIs (2026-11-17).
MIRRORS = {("IDR", "binance")}


def books() -> pd.DataFrame:
    """Each (target fiat, coin, exchange_id) with a live book holding MIN_SHARE or more of the fiat's
    24-hour volume in the coin, that `share`, coin as BTC or USDT. Stale tickers and MIRRORS are out;
    CoinGecko's anomaly flag stays in, since it marks every KRW book for the kimchi premium."""
    tickers = pd.read_parquet(rawdata_root() / TICKERS)
    live = tickers[(tickers["fetched"] == SNAPSHOT) & ~tickers["is_stale"]]
    live = live[~pd.MultiIndex.from_frame(live[["target", "exchange_id"]]).isin(MIRRORS)]
    volume = live.groupby(["target", "coin_id", "exchange_id"])["volume_usd"].sum()
    share = (volume / volume.groupby(["target", "coin_id"]).transform("sum")).rename("share")
    kept = share[share >= MIN_SHARE].reset_index()
    return kept.assign(coin=kept["coin_id"].map(COINS))[["target", "coin", "exchange_id", "share"]]


def foreign_access() -> pd.DataFrame:
    """FOREIGN's rows: currency, exchange_id, foreign (o, △, x or ?), name, url, note."""
    return pd.read_csv(rawdata_root() / FOREIGN, keep_default_na=False)


def exchange_counts(currencies: tuple[str, ...]) -> pd.DataFrame:
    """`books` counted by fiat (rows, `currencies` alone) and coin: every exchange (BTC, USDT) and
    those FOREIGN marks OPEN (BTC foreign, USDT foreign); every exchange must be in FOREIGN."""
    kept = books()
    kept = kept[kept["target"].isin(currencies)].merge(
        foreign_access()[["currency", "exchange_id", "foreign"]],
        left_on=["target", "exchange_id"], right_on=["currency", "exchange_id"], how="left",
        validate="many_to_one")
    missing = kept[kept["foreign"].isna()]
    if len(missing):
        raise ValueError(f"no foreign access row for {sorted(zip(missing['target'], missing['exchange_id']))}")
    kept["foreign"] = kept["foreign"] == OPEN
    counts = kept.groupby(["target", "coin"]).agg(every=("exchange_id", "size"), foreign=("foreign", "sum"))
    counts = counts.unstack(fill_value=0)
    return pd.DataFrame({f"{coin}{'' if kind == 'every' else ' foreign'}": counts[(kind, coin)].astype(int)
                         for kind, coin in counts.columns})


LIMITS = "cap_ctrl/remittance_limits.csv"


def limits() -> pd.DataFrame:
    """`bank_cap` by the index's country name."""
    return pd.read_csv(rawdata_root() / LIMITS, index_col="country")[["bank_cap"]]


MOSTLY = 0.5
KOREA, TETHER = {"upbit", "bithumb"}, "tether"


def name(address: str, labels: dict, tags: dict, mixes: pd.DataFrame) -> tuple[str, str]:
    """The receiver's name for its bar, and its colour group."""
    label = labels.get(address) or tags.get(address)
    if label:
        key = label.split()[0].lower().rstrip(":")
        group = "korea" if key in KOREA else "tether" if key == TETHER else "exchange"
        return label, group
    mix = mixes[(mixes["address"] == address) & (mixes["entity"] != "unlabelled")]
    total = mixes.loc[mixes["address"] == address, "usdt"].sum()
    if len(mix) and mix["usdt"].max() >= MOSTLY * total:
        entity = mix.loc[mix["usdt"].idxmax(), "entity"]
        return "→" + (entity.upper() if len(entity) <= 3 else entity.title()), "exchange"
    return "?", "unknown"
