"""Gold: the panels papers_dollar's regression tables are estimated on, each built by the call its script makes
and saved as output/gold/<name>.parquet, beside manifest.json with each panel's rows, span and
columns; a parquet no panel names any more is removed. Nothing reads them back; `--check` rebuilds
every panel and names any that no longer matches, so a panel older than the code shows. Matching
allows 1e-9 of each float column's largest value (TOL): parallel sums over the trade ticks differ in
the last bits from run to run.

  upbit_netbuy_daily      t_netside_premium_corr's (Table 2): each crypto's daily NetBuy in BTC at
                          Upbit, NaN outside its book's span, beside K
  upbit_kimchi_10min      t_target_legs_kimchi_regime's design (Table 4)
  upbit_dollar_10min      t_target_legs_dollar_regime's design (Table 5)
  upbit_gross_10min       its design beside each crypto's In and Out (Table A8)
  dollar_share_10min      t_dollar_share's K, D and C per currency (Table 6), long: `currency` beside
                          the bin, a bin kept where any premium's books trade; C where the table
                          prints it, not the dollar's or JPY's
  exchange_netbuy_10min   t_target_legs_netbuy_exchange's K frames (Table 7) beside each NetBuy
                          before clipping, raw_NBuy_<c> (Table 6's Panel B), long: `book` beside
                          the bin
  exchange_10min          t_target_legs_dollar_netside_exchange's frames (Table 9), long: `book`
                          beside the bin
  exchange_gross_10min    the same beside each exchange's USDT In and Out (Table A10)
  upbit_netside_10min     t_target_legs_dollar_netside's Upbit frame (Table A3)
  coinbase_netside_10min  the same runner's Coinbase USDT/USD frame (Table A3)

    ./py analysis/c0_data/gold/g_panels.py [--check]
"""

import argparse
import io
import json
import pathlib

import pandas as pd

from analysis.c3_border.close import t_dollar_share as share
from analysis.c3_border.close import t_target_legs_dollar_netside as netside_books
from analysis.c3_border.close import t_target_legs_dollar_netside_exchange as exchange
from analysis.c3_border.close import t_target_legs_dollar_regime as dollar_regime
from analysis.c3_border.close import t_target_legs_kimchi_regime as kimchi_regime
from analysis.c3_border.close import t_target_legs_netbuy_exchange as netbuy
from analysis.c3_border.flows import t_netside_premium_corr as netside_corr
from core.io.prices import premium_daily

OUT = pathlib.Path(__file__).resolve().parents[3] / "output" / "gold"


def _netbuy_daily() -> pd.DataFrame:
    flows = {c.upper(): netside_corr.daily(c) for c in netside_corr.CRYPTOS}
    k = premium_daily("upbit", "K", keep_martial_law=True)["K"]
    # Not pd.concat: in pandas 3.0, given `sort` (its coming default is False), its union of daily
    # indexes drops a later series' days past the first's end.
    return pd.DataFrame({**flows, "K": k}).rename_axis("day")


def _share() -> pd.DataFrame:
    # C's bins need bitcoin's and the USDT book's prints, so every one is among books()' bins and
    # assign() drops none.
    frames = [share.premia(share.books(currency, venue, source, book))
              .assign(C=share.crypto(currency, venue, source, book)
                      if book and currency != share.HOME[0] else float("nan"), currency=currency)
              for currency, venue, source, book, *_ in share.COUNTRIES]
    return pd.concat(frames).dropna(how="all", subset=["K", "D", "C"])[["currency", "K", "D", "C"]]


def _netbuy() -> dict[str, pd.DataFrame]:
    """Table 7's K frames, each NetBuy's raw value on the frame's bins beside its clipped leg."""
    return {book: frame.assign(**{f"raw_{key}": netbuy.raw_net_buy(book, c).reindex(frame.index)
                                  for c, (_, key) in netbuy.LEGS.items() if key in frame})
            for book, frame in netbuy.frames().items()}


def _long(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    long = pd.concat([frame.assign(book=book) for book, frame in frames.items()])
    return long[["book", *long.columns.drop("book")]]


def panels() -> dict[str, pd.DataFrame]:
    dollar = dollar_regime.design()
    books = {book: exchange.frame(book) for book in exchange.books()}
    return {"upbit_netbuy_daily": _netbuy_daily(),
            "upbit_kimchi_10min": kimchi_regime.design(),
            "upbit_dollar_10min": dollar,
            "upbit_gross_10min": dollar_regime.with_sides(dollar),
            "upbit_netside_10min": netside_books.upbit(winsor=True),
            "coinbase_netside_10min": netside_books.abroad("coinbase_usd", winsor=True),
            "dollar_share_10min": _share(),
            "exchange_netbuy_10min": _long(_netbuy()),
            "exchange_10min": _long(books),
            "exchange_gross_10min": _long({book: exchange.with_sides(book, frame)
                                           for book, frame in books.items()})}


# Of each float column's largest value, not of each cell: a net (buy less sell) near zero keeps the
# summing noise of its two large sides, a tiny absolute miss that is a large share of the net.
TOL = 1e-9


def _as_stored(frame: pd.DataFrame) -> pd.DataFrame:
    buffer = io.BytesIO()
    frame.to_parquet(buffer)
    return pd.read_parquet(buffer)


def _matches(frame: pd.DataFrame, path: pathlib.Path) -> bool:
    if not path.exists():
        return False
    built, disk = _as_stored(frame), pd.read_parquet(path)
    if not built.index.equals(disk.index) or list(built.columns) != list(disk.columns):
        return False
    for col in built.columns:
        a, b = built[col], disk[col]
        if pd.api.types.is_float_dtype(a) and pd.api.types.is_float_dtype(b):
            scale = max(float(b.abs().max(skipna=True) or 0.0), 1.0)
            if not a.isna().equals(b.isna()) or ((a - b).abs() > TOL * scale).any():
                return False
        elif not a.equals(b):
            return False
    return True


def _entry(frame: pd.DataFrame) -> dict:
    stamps = frame.index.to_series()
    return {"rows": len(frame), "first": str(stamps.min()), "last": str(stamps.max()),
            "columns": list(map(str, frame.columns))}


def write(built: dict[str, pd.DataFrame]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for name, frame in built.items():
        path = OUT / f"{name}.parquet"
        frame.to_parquet(path)
        if not _matches(frame, path):
            raise ValueError(f"{path} does not read back as written")
        manifest[name] = _entry(frame)
    for path in OUT.glob("*.parquet"):
        if path.stem not in built:
            path.unlink()
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def check(built: dict[str, pd.DataFrame]) -> list[str]:
    manifest = json.loads((OUT / "manifest.json").read_text())
    stale = [name for name, frame in built.items() if not _matches(frame, OUT / f"{name}.parquet")]
    return stale + sorted(manifest.keys() - built.keys())


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__,
                                   formatter_class=argparse.RawDescriptionHelpFormatter)
    args.add_argument("--check", action="store_true", help="rebuild and compare, write nothing")
    only_check = args.parse_args().check
    built = panels()
    if only_check:
        stale = check(built)
        print("\n".join(f"stale  {name}" for name in stale) or "gold matches the code")
        raise SystemExit(1 if stale else 0)
    write(built)
