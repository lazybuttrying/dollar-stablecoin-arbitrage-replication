"""Table 4's exchanges by currency, whether a non-resident of the fiat's country may open an account
and deposit and withdraw the fiat there (`reference.FOREIGN`), each exchange's name linking the page
that says so; rows in Table 4's order, capital control first, each row's exchanges by their larger
share of the fiat's BTC or USDT volume.

-> output/tables/c0_data/describe/t_foreign_access_slide
"""
import pandas as pd

from analysis.c3_border.close.t_dollar_share import CONTROL_EDITIONS, COUNTRIES
from core.io.rawdata import group_of
from core.io.reference import EURO, OPEN, books, foreign_access, mean_capital_control
from core.render import tex

# No $...$: a cell holding one skips tex's escaping, and the links' URLs need it.
MARK = {"o": "o", "△": r"\(\triangle\)", "x": "x", "?": "?"}
PER_LINE = 7
COUNTS = (("BTC", "BTC"), ("USDT", "USDT"))


def exchanges(listed: pd.DataFrame, access: pd.DataFrame) -> str:
    """The currency's exchanges as linked names with their mark, PER_LINE a line."""
    order = listed.groupby("exchange_id")["share"].max().sort_values(ascending=False).index
    rows = access.set_index("exchange_id").loc[order]
    items = [rf"\srclink{{{r.url}}}{{{r['name']}}} {MARK[r.foreign]}" for _, r in rows.iterrows()]
    return "\n".join(", ".join(items[i:i + PER_LINE]) for i in range(0, len(items), PER_LINE))


def table() -> pd.DataFrame:
    controls = mean_capital_control(CONTROL_EDITIONS)
    country = {currency: name for currency, _, _, _, name, _ in COUNTRIES}
    listed, access = books(), foreign_access()
    body = {}
    for currency in sorted(country, key=lambda c: (-controls[country[c]], country[c])):
        mine = listed[listed["target"] == currency]
        open_ = access[access["currency"] == currency]
        foreign = set(open_.loc[open_["foreign"] == OPEN, "exchange_id"])
        label = f"{'Euro area' if country[currency] == EURO else country[currency]} ({currency})"
        body[label] = {head: f"{len(foreign & set(mine.loc[mine['coin'] == coin, 'exchange_id']))}/"
                             f"{(mine['coin'] == coin).sum()}" for head, coin in COUNTS}
        body[label]["Exchanges"] = exchanges(mine, open_)
    columns = pd.MultiIndex.from_tuples([("Foreign/all", h) for h, _ in COUNTS] + [("", "Exchanges")])
    frame = pd.DataFrame(body).T
    frame.columns = columns
    return frame


if __name__ == "__main__":
    tex.write_tabular([("", table())], "t_foreign_access_slide", group=group_of(__file__))
