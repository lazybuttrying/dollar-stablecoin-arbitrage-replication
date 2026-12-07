"""Each crypto's share of Upbit's monthly KRW trading value, BTC, USDT, ETH, SOL, XRP and DOGE named
and every other KRW book held as Others, Jan. 2022 -- Aug. 2025, the last full month the 36 books
Others draws on are all there; 18 remain after.

-> output/figures/c3_border/flows/f_krw_value_share.png, .csv
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as mc
import matplotlib.dates as md
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from core.io import volume
from core.io.rawdata import group_of
from core.render import figure

START = "2022-01-01"
END = "2025-08-31"
NAMED = ("btc", "usdt", "eth", "sol", "xrp", "doge")
COLORS = ("#1f4e9c", "#14a38b", "#7a5cc7", "#d9822b", "#c7a21a", "#c0392b", "#c9c7bf")
INK, MUTED, SURF = "#1f1f1d", "#5f5e58", "#fcfcfb"
# Bands filled at this share of their color, so a printed page spends little ink; a pale band keeps
# its color on its top edge, and the bands a figure hatches read without color (CVD, grayscale).
TINT = 0.3
HATCH = {"btc": "///", "usdt": "\\\\\\"}
# A hatched band is also named inside itself, for low vision, where it stays tall enough for the name
# over the months the name spans; a thinner band is named only in the legend.
LABEL_PT = 11


def shares() -> pd.DataFrame:
    krw = volume.daily_krw_all("upbit", START)
    frame = krw[list(NAMED)].copy()
    frame["others"] = krw.drop(columns=list(NAMED)).sum(axis=1)
    monthly = frame.loc[:END].resample("MS").sum()
    return monthly.div(monthly.sum(axis=1), axis=0)


def name_band(ax, bottom: pd.Series, top: pd.Series, label: str) -> None:
    box = ax.get_position()
    width, height = box.width * ax.figure.get_figwidth(), box.height * ax.figure.get_figheight()
    # The boxed name about 0.6 em a letter plus 1 em wide and 1.6 em tall; two months spare keep it off
    # the axis ends.
    span = (len(label) * 0.6 + 1) * LABEL_PT / 72 / width * (len(top) - 1)
    months = int(np.ceil(span)) // 2 * 2 + 3
    floor = bottom.rolling(months, center=True).max()
    room = top.rolling(months, center=True).min() - floor
    if room.max() < 1.6 * LABEL_PT / 72 / height:
        return
    at = room.idxmax()
    ax.text(at, floor[at] + room[at] / 2, label, ha="center", va="center", fontsize=LABEL_PT, color=INK,
            bbox={"boxstyle": "round,pad=0.2", "facecolor": SURF, "edgecolor": "none"})


def stack(ax, frame: pd.DataFrame, colors, labels, hatches: dict[str, str]) -> None:
    surface = np.array(mc.to_rgb(SURF))
    top = frame.cumsum(axis=1)
    bottom = top.shift(axis=1, fill_value=0.0)
    for column, color, label in zip(frame.columns, colors, labels):
        pale = surface + TINT * (np.array(mc.to_rgb(color)) - surface)
        ax.fill_between(frame.index, bottom[column], top[column], facecolor=pale, edgecolor=color, lw=0,
                        hatch=hatches.get(column), hatch_linewidth=0.9, label=label)
        ax.plot(frame.index, top[column], color=color, lw=1.0)
        if column in hatches:
            name_band(ax, bottom[column], top[column], label)
    ax.set_facecolor(SURF)
    ax.set_xlim(frame.index[0], frame.index[-1])
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.xaxis.set_major_locator(md.YearLocator())
    ax.xaxis.set_major_formatter(md.DateFormatter("%Y"))
    ax.tick_params(colors=MUTED, labelsize=9)
    figure.despine(ax)


def main() -> None:
    frame = shares()
    fig, ax = plt.subplots(figsize=(12, 5.2))
    fig.patch.set_facecolor(SURF)
    stack(ax, frame, COLORS, [c.upper() if c in NAMED else "Others" for c in frame.columns], HATCH)
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles[::-1], labels[::-1], frameon=False, fontsize=9, loc="center left",
              bbox_to_anchor=(1.01, 0.5))
    print(figure.save(fig, "f_krw_value_share", group_of(__file__), dpi=150, facecolor=SURF,
                      bbox_inches="tight"))
    plt.close(fig)
    long = frame.stack().rename_axis(["month", "crypto"]).rename("share").reset_index()
    figure.save_numbers(long, "f_krw_value_share", group_of(__file__))


if __name__ == "__main__":
    main()
