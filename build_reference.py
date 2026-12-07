"""The few numbers replicate.py needs beside the gold panels, computed from the raw data (not
shipped) with the paper's own functions and written to data/reference.json:

  capital_control   each country's 1 - Heritage Investment Freedom / 100, the mean of the 2024 --
                    2026 editions, Table 6's
  exchange_counts   each currency's CoinGecko exchange counts, Table 6's
  control_by_book   each order book's fiat's capital control, Table 7's column groups
  control_by_year   each exchange's capital control in each year's edition, Table 9's groups
  exchange_order    the exchanges in Table 8's order (capital control, then mean dollar premium),
                    Table A10's columns

    python build_reference.py      (needs rawdata/ beside this folder, or KP_RAWDATA)
"""
import json
import pathlib

from analysis.c3_border.close import t_dollar_share as share
from analysis.c3_border.close import t_target_legs_dollar_netside_exchange as exchange
from analysis.c3_border.close import t_target_legs_dollar_netside_groups as groups
from core.io.fiat import BOOKS, BTC_BOOKS
from core.io.reference import exchange_counts, mean_capital_control

OUT = pathlib.Path(__file__).resolve().parent / "data" / "reference.json"


if __name__ == "__main__":
    currencies = tuple(currency for currency, *_ in share.COUNTRIES)
    books = tuple(dict.fromkeys([*BOOKS, *BTC_BOOKS]))
    reference = {
        "capital_control": mean_capital_control(share.CONTROL_EDITIONS).to_dict(),
        "exchange_counts": exchange_counts(currencies).to_dict(orient="index"),
        "control_by_book": exchange.controls(books),
        "control_by_year": {year: exchange.controls(exchange.books(), (year,)) for year in groups.YEARS},
        "exchange_order": exchange.ordered(tuple(exchange.books()), exchange.mean_dollar)}
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(reference, indent=2, default=lambda value: value.item()) + "\n")
    print(OUT.read_text()[-1500:])
