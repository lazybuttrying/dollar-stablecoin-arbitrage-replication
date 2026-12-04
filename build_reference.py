"""The few numbers replicate.py needs beside the gold panels, computed from the raw data (not
shipped) with the paper's own functions and written to data/reference.json:

  usdt_sd           USDT NetIn's standard deviation in million USDT, the SD row of
                    t_target_legs_dollar_regime_sd
  capital_control   each country's 1 - Heritage Investment Freedom / 100, t_dollar_share's
  exchange_counts   each currency's CoinGecko exchange counts, t_dollar_share's
  exchange_order    the exchange table's books, largest mean daily volume first

    python build_reference.py      (needs rawdata/ beside this folder, or KP_RAWDATA)
"""
import json
import pathlib

from analysis.c3_border.close import t_dollar_share as share
from analysis.c3_border.close import t_target_legs_dollar_netside_exchange as exchange
from analysis.c3_border.close import t_target_legs_dollar_regime as dollar
from core.io.reference import exchange_counts, mean_capital_control

OUT = pathlib.Path(__file__).resolve().parent / "data" / "reference.json"


def exchange_order() -> list[str]:
    volumes = {book: exchange.daily_volume(book).mean() for book in exchange.books()}
    return sorted(volumes, key=lambda book: volumes[book], reverse=True)


if __name__ == "__main__":
    currencies = tuple(currency for currency, *_ in share.COUNTRIES)
    reference = {
        "usdt_sd": dollar.usdt_sd(),
        "capital_control": mean_capital_control(share.CONTROL_EDITIONS).to_dict(),
        "exchange_counts": exchange_counts(currencies).to_dict(orient="index"),
        "exchange_order": exchange_order()}
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(reference, indent=2, default=lambda value: value.item()) + "\n")
    print(OUT.read_text())
