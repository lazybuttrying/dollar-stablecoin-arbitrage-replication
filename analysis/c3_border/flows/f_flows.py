"""Each crypto's Upbit NetSide and dRsv beside BTC's, 7-day centered means, in BTC and in won.

BTC: each crypto's won over Upbit's BTC/KRW of the same minute (in_btc). Won: NetSide at each
trade's own price; dRsv in BTC put back in won at the day's mean BTC/KRW. Days with K at or below
-10 bp are shaded; each half-year carries corr(NetSide, dRsv) of the drawn means.

-> output/figures/c3_border/flows/f_flows_{btc,krw}_{usdt_eth_xrp,sol_trx_doge}.png,
   f_flows_krw_usdt_slide.png
"""
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as md
import matplotlib.patches as mp
import matplotlib.pyplot as plt

from core.io import rawdata, upbit
from core.io.prices import premium_daily
from core.io.rawdata import group_of
from core.render import figure
from core.render.labels import PREMIUM

START, END = "2022-05-01", "2026-09-30"
USDT_LISTING = pd.Timestamp("2024-06-07")
SLIDE_TEXT = 12
SHADE_BP = -10.0
GROUPS = {"usdt_eth_xrp": ["usdt", "eth", "xrp"], "sol_trx_doge": ["sol", "trx", "doge"]}
NETSIDE, DRSV, INK, MUTED, BAND, SURF = "#eb6834", "#1baf7a", "#1f1f1d", "#5f5e58", "#e4e3df", "#fcfcfb"
PANELS = {pd.Timestamp("2022-05-01"): "Panel B →", pd.Timestamp("2023-12-31"): "← Panel B end",
          pd.Timestamp("2024-06-10"): "Panel A →", pd.Timestamp("2026-09-19"): "← Panel A end"}
UNITS = {
    "btc": dict(label="BTC", lo=-2200, hi=900,
                note="cryptos in BTC at Upbit's BTC/KRW of the same minute"),
    "krw": dict(label="billion KRW", lo=-250, hi=150,
                note="flows in won: NetSide at each trade's price, dRsv at the day's mean KRW price"),
}


def flows(crypto: str, unit: str) -> pd.DataFrame:
    days = pd.date_range(START, END, freq="D")
    netside, drsv = upbit.net_side(crypto), upbit.reserve_net(crypto)
    if unit == "krw":
        netside = rawdata.won(crypto, "D")["NetSide"] / 1e9
        drsv = upbit.reserve_net_won(crypto) / 1e9
    return pd.DataFrame({"NetSide": netside.reindex(days), "dRsv": drsv.reindex(days)})


def smooth(series: pd.Series) -> pd.Series:
    return series.rolling(7, center=True, min_periods=4).mean()


def shade(ax, low: pd.Series) -> None:
    edge = low.astype(int).diff().fillna(int(low.iloc[0]))
    ends = list(low.index[edge == -1]) + ([low.index[-1]] if low.iloc[-1] else [])
    for a, b in zip(low.index[edge == 1], ends):
        ax.axvspan(a, b, color=BAND, lw=0, zorder=0)


def half_year_rho(ax, a: pd.Series, b: pd.Series, top: float) -> None:
    edges = pd.date_range("2022-01-01", "2027-01-01", freq="6MS")
    for lo, hi in zip(edges[:-1], edges[1:]):
        if lo > a.index[0]:
            ax.axvline(lo, color="#c9c8c2", lw=0.7, zorder=1)
        pair = pd.concat([a[lo:hi - pd.Timedelta(days=1)], b[lo:hi - pd.Timedelta(days=1)]], axis=1).dropna()
        if len(pair) < 30:
            continue
        mid = max(lo, a.index[0]) + (min(hi, a.index[-1]) - max(lo, a.index[0])) / 2
        ax.text(mid, top, f"ρ {pair.iloc[:, 0].corr(pair.iloc[:, 1]):+.2f}", ha="center", va="top",
                fontsize=7.5, color=INK, zorder=5,
                bbox=dict(boxstyle="round,pad=0.15", fc=SURF, ec="none", alpha=0.85))


def end_labels(ax, lines: list[tuple[pd.Series, str]], gap: float) -> None:
    tips = sorted([[s.dropna().iloc[-1], name, s.dropna().index[-1]] for s, name in lines])
    if tips[1][0] - tips[0][0] < gap:
        mid = (tips[0][0] + tips[1][0]) / 2
        tips[0][0], tips[1][0] = mid - gap / 2, mid + gap / 2
    for y, name, x in tips:
        ax.annotate(name, (x, y), xytext=(6, 0), textcoords="offset points", va="center",
                    fontsize=8.5, color=MUTED, annotation_clip=False)


def panel(ax, n: int, crypto: str, unit: str, low: pd.Series | None,
          limits: tuple[float, float] | None = None, start: pd.Timestamp | None = None,
          names: tuple[str, str] = ("NetSide", "ΔReserve")) -> None:
    spec = UNITS[unit]
    lo, hi = limits or (spec["lo"], spec["hi"])
    frame = flows(crypto, unit).loc[start:]
    a, b = smooth(frame["NetSide"]), smooth(frame["dRsv"])
    if low is not None:
        shade(ax, low)
    for x in PANELS:
        ax.axvline(x, color="#8f8e88", lw=0.9, ls=(0, (2, 2)), zorder=2)
    ax.axhline(0, **figure.ZERO)
    cut = False
    for line, color, name in [(a, NETSIDE, names[0]), (b, DRSV, names[1])]:
        ax.plot(line.index, line, color=color, lw=1.3, zorder=3)
        if line.min() < lo:
            cut, at = True, line.idxmin()
            ax.annotate(f"{name} {at:%Y-%m-%d}: {line.min():,.0f}", (at, lo), xytext=(8, 10),
                        textcoords="offset points", fontsize=8, color=MUTED,
                        arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.6))
    ax.set_ylim(lo, hi)
    half_year_rho(ax, a, b, hi - 0.04 * (hi - lo))
    end_labels(ax, [(a, names[0]), (b, names[1])], 0.07 * (hi - lo))
    if n == 1:
        for x, text in PANELS.items():
            right = "→" in text
            ax.annotate(text, (x, lo), xytext=(3 if right else -3, 4), textcoords="offset points",
                        ha="left" if right else "right", va="bottom", fontsize=8, color=MUTED)
    listing = " (from 7 Jun 2024, the USDT/KRW listing)" if crypto == "usdt" else ""
    ax.set_title(f"{n}. {crypto.upper()}, {spec['label']}{listing}" + ("  [axis cut]" if cut else ""),
                 loc="left", fontsize=10, color=INK)
    figure.despine(ax)
    ax.set_facecolor(SURF)
    ax.tick_params(colors=MUTED, labelsize=8.5)
    ax.grid(axis="y", color="#ecebe7", lw=0.6)


def draw(cryptos: list[str], unit: str, low: pd.Series, name: str) -> None:
    fig, axes = plt.subplots(4, 1, figsize=(14, 11.5), sharex=True, gridspec_kw={"hspace": 0.32})
    fig.patch.set_facecolor(SURF)
    for n, (ax, crypto) in enumerate(zip(axes, cryptos + ["btc"]), 1):
        panel(ax, n, crypto, unit, low)
    handles = [plt.Line2D([], [], color=NETSIDE, lw=1.8), plt.Line2D([], [], color=DRSV, lw=1.8),
               mp.Patch(color=BAND)]
    axes[0].legend(handles, ["NetSide = buyer − seller initiated", "ΔReserve = out − in",
                             f"K ≤ {SHADE_BP:g} bp (daily)"],
                   loc="lower right", frameon=False, fontsize=8.5, ncol=3, bbox_to_anchor=(1, 1.04))
    axes[-1].xaxis.set_major_locator(md.MonthLocator(bymonth=[1, 7]))
    axes[-1].xaxis.set_major_formatter(md.DateFormatter("%Y-%m"))
    axes[-1].set_xlim(low.index[0], low.index[-1] + pd.Timedelta(days=80))
    fig.suptitle("Upbit daily, 1 May 2022 – 30 Sep 2026, 7-day centered means; all panels share one "
                 f"y-range\n{UNITS[unit]['note']}\n"
                 "ρ = corr(NetSide, ΔReserve) of the drawn 7-day means within each half-year",
                 x=0.05, ha="left", fontsize=10.5, color=INK, y=0.985)
    path = figure.save(fig, name, group_of(__file__), dpi=150, facecolor=SURF, bbox_inches="tight")
    plt.close(fig)
    print(path)


PREMIA = (("D", "#2f6db5", (0, (3, 1.5))), ("C", INK, "-"))


def premia(ax, flow_limits: tuple[float, float]) -> list:
    """Upbit's daily D (dashed) and C in bp on `ax`, scaled so its zero sits level with the flows'
    zero at `flow_limits`; their handles."""
    days = pd.date_range(USDT_LISTING, END, freq="D")
    levels = {name: premium_daily("upbit", name, keep_martial_law=True)[name].reindex(days)
              for name, _, _ in PREMIA}
    lo, hi = flow_limits
    both = pd.concat(levels.values())
    scale = 1.08 * max(both.max() / hi, both.min() / lo)
    handles = [ax.plot(levels[name].index, levels[name], color=color, lw=1.0, ls=style,
                       zorder=2)[0] for name, color, style in PREMIA]
    ax.set_ylim(lo * scale, hi * scale)
    ax.set_ylabel("bp", color=MUTED, fontsize=SLIDE_TEXT)
    ax.tick_params(colors=MUTED, labelsize=SLIDE_TEXT)
    ax.spines["top"].set_visible(False)
    return handles


# NetSide is buyer less seller initiated: on the slides, NBuy.
SLIDE_LIMITS = (-60, 150)


def draw_slide() -> None:
    """USDT's NBuy in won from its listing on, Upbit's D and C on a second axis whose zero sits
    level with NBuy's, for the contribution slide; a dark zero line and slide-sized text."""
    fig, ax = plt.subplots(figsize=(8.4, 3.1))
    fig.patch.set_facecolor(SURF)
    nbuy = smooth(flows("usdt", "krw")["NetSide"].loc[USDT_LISTING:])
    line, = ax.plot(nbuy.index, nbuy, color=NETSIDE, lw=1.3, zorder=3)
    ax.set_ylim(*SLIDE_LIMITS)
    ax.set_ylabel("USDT NBuy, KRW bn", color=MUTED, fontsize=SLIDE_TEXT)
    ax.tick_params(colors=MUTED, labelsize=SLIDE_TEXT)
    ax.grid(axis="y", color="#ecebe7", lw=0.6)
    figure.despine(ax)
    ax.axhline(0, **(figure.ZERO | {"zorder": 2.5}))
    ax2 = ax.twinx()
    lines = premia(ax2, SLIDE_LIMITS)
    ax.set_zorder(ax2.get_zorder() + 1)
    ax.patch.set_visible(False)
    ax2.set_facecolor(SURF)
    ax.legend([line, *lines], ["NBuy", *(PREMIUM[name] for name, _, _ in PREMIA)],
              loc="lower right", bbox_to_anchor=(1, 1.0), frameon=False, fontsize=SLIDE_TEXT,
              ncol=3)
    ax.xaxis.set_major_locator(md.MonthLocator(bymonth=[1, 7]))
    ax.xaxis.set_major_formatter(md.DateFormatter("%Y-%m"))
    ax.set_xlim(USDT_LISTING, pd.Timestamp(END) + pd.Timedelta(days=60))
    path = figure.save(fig, "f_flows_krw_usdt_slide", group_of(__file__), dpi=200, facecolor=SURF,
                       bbox_inches="tight")
    plt.close(fig)
    print(path)


def main() -> None:
    k = premium_daily("upbit", "K", keep_martial_law=True)["K"].reindex(pd.date_range(START, END, freq="D"))
    low = k <= SHADE_BP
    for unit in UNITS:
        for key, cryptos in GROUPS.items():
            draw(cryptos, unit, low, f"f_flows_{unit}_{key}")
    draw_slide()


if __name__ == "__main__":
    main()
