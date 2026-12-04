"""`f_flows_d`'s figure split for slides_dollar's frames, its $\\Delta\\mathit{Reserve}$ panel
dropped: K above BTC's NetBuy, then D above USDT's, each legend's correlation against the premium
drawn above it. NetBuy in BTC, as the H1 regressions take it. The K figure carries the Empirical
Design frame's pointers: where the premium rises and falls, and the buys (outflows, withdrawals)
and sells (inflows, deposits) under them.

Run from the repository root: ./py analysis/slides/context/f_flows_netside.py
-> output/figures/slides/context/flows_k_btc.png, flows_k_btc.csv, flows_d_usdt.png,
   flows_d_usdt.csv
"""
import pandas as pd

from analysis.c3_border.flows.f_flows import INK
from analysis.slides.context.f_flows_d import CRYPTOS, main

NETSIDE = {"NetSide": r"$\mathit{NetBuy}$ (buy − sell), BTC"}
BTC = CRYPTOS["btc"][0]
TEXT = {"fontsize": 17, "fontweight": "bold"}


def drawn(ax) -> pd.Series:
    """The panel's plotted series (its longest line, not the zero line), by day."""
    line = max(ax.lines, key=lambda line: len(line.get_xdata()))
    return pd.Series(line.get_ydata(), index=pd.to_datetime(line.get_xdata())).dropna()


def pointers(axes) -> None:
    """The user's sketch drawn on the data. Beside the premium, arrows along its rise to the first
    peak (Jan-Feb 2025) and its fall from the second (autumn 2025). Under them, forces on the flow
    line: on the rise a buy pushes it up from below and an outflow pulls it up, on the fall an inflow
    presses it down and a sell pulls it down."""
    premium, flow = axes
    gap = pd.Timedelta
    level = drawn(premium).rolling(9, center=True, min_periods=1).mean()
    first = level["2025-01-01":"2025-03-31"].idxmax()
    second = level["2025-09-01":"2025-12-31"].idxmax()
    premium.set_ylim(top=1300)
    along = {"arrowstyle": "-|>", "color": INK, "lw": 3, "mutation_scale": 24}
    for text, start, end, shift, side in (
            ("ΔPremium > 0", first - gap(days=40), first - gap(days=4), (-25, 170), "right"),
            ("ΔPremium < 0", second + gap(days=4), second + gap(days=40), (20, 190), "left")):
        tail = (start + gap(days=shift[0]), level.asof(start) + shift[1])
        head = (end + gap(days=shift[0]), level.asof(end) + shift[1])
        premium.annotate("", xy=head, xytext=tail, arrowprops=along)
        anchor, x = (head, head[0] - gap(days=8)) if side == "right" else (tail, tail[0])
        premium.text(x, anchor[1] + 40, text, color=INK, ha=side, va="bottom", **TEXT)
    line = drawn(flow)
    flow.set_ylim(-1400, 1150)
    force = {"arrowstyle": "-|>", "color": BTC, "lw": 3.5, "mutation_scale": 30}
    pull = force | {"connectionstyle": "arc3,rad=-0.3"}
    # Where the flow climbs most in the week before the first peak, and falls most around the second.
    week = line.diff(7)
    rise = week[first - gap(days=60):first].idxmax() - gap(days=3)
    fall = week[second - gap(days=30):second + gap(days=40)].idxmin() - gap(days=3)
    up, down = line.asof(rise), line.asof(fall)
    flow.annotate("", xy=(rise, up - 40), xytext=(rise, up - 820), arrowprops=force)
    flow.text(rise, up - 860, "Buy", color=BTC, ha="center", va="top", **TEXT)
    flow.annotate("", xy=(rise - gap(days=60), 560), xytext=(rise - gap(days=4), up + 40), arrowprops=pull)
    flow.text(rise - gap(days=95), 590, "Outflow\n(Withdrawal)", color=BTC, ha="center", va="bottom", **TEXT)
    flow.annotate("", xy=(fall + gap(days=4), down + 40), xytext=(fall + gap(days=60), 560), arrowprops=pull)
    flow.text(fall + gap(days=95), 590, "Inflow\n(Deposit)", color=BTC, ha="center", va="bottom", **TEXT)
    flow.annotate("", xy=(fall, down - 820), xytext=(fall, down - 40), arrowprops=force)
    flow.text(fall, down - 860, "Sell", color=BTC, ha="center", va="top", **TEXT)


if __name__ == "__main__":
    for name, premium, crypto, title in (("flows_k_btc", "K", "btc", "Kimchi Premium, bp"),
                                         ("flows_d_usdt", "D", "usdt", "Dollar Premium, bp")):
        main(flows=NETSIDE, name=name, corr_against=premium, end="2026-08-31",
             lines=((premium, INK, 1.0, 3),), cryptos=(crypto,), unit="btc",
             premium_title=title, height=6.2, width=10.5, weight="bold",
             annotate=pointers if premium == "K" else None)
