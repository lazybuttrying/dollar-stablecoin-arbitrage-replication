"""The flow variables' one written definition, for every caption and spec to share: target crypto i,
vehicle crypto j, venue v, time t (a day or a bin, by table)."""

TRADED_INIT = r"\textstyle\sum \mathit{BuyerInit}_{i,t} - \sum \mathit{SellerInit}_{i,t}"
NETSIDE = r"\mathit{NetSide}_{i,t} = " + TRADED_INIT
# A quantity's dollar value, where a table reports flows in dollars.
NETSIDE_USD = NETSIDE + r", \text{ in dollars } \mathit{NetSide}_{i,t} \times P^{i/USDT}_{Binance,t}"
# The chain's bins: each taker trade's won.
NET_TURNOVER = r"\mathit{NetTurnover}_{i,t} = " + TRADED_INIT
TURNOVER = (r"\mathit{Turnover}_{i,t} = \textstyle\sum \mathit{BuyerInit}_{i,t} + "
            r"\sum \mathit{SellerInit}_{i,t}")
_RSV = r"\Delta \mathit{Reserve}_{i,v,t} = "
_OUT_IN = r"\mathit{Out}_{i,v,t} - \mathit{In}_{i,v,t}"
DRSV_UNITS = _RSV + r"\mathit{Reserve}_{i,v,t} - \mathit{Reserve}_{i,v,t+1} = " + _OUT_IN
# One venue's, where a table has no other.
DRSV = (r"\Delta \mathit{Reserve}_{i,t} = \mathit{Reserve}_{i,t} - \mathit{Reserve}_{i,t+1} = "
        r"\mathit{Out}_{i,t} - \mathit{In}_{i,t}")
DRSV_USD = (DRSV_UNITS + r", \text{ in dollars } \Delta \mathit{Reserve}_{i,v,t} \times "
            r"P^{i/USDT}_{Binance,t}")
NETFLOW = (r"\mathit{Netflow}_{i,t} = \mathit{Out}_{i,t} - \mathit{In}_{i,t} = "
           r"\textstyle\sum_{\tau \in t} w^{out}_{\tau} - \sum_{\tau \in t} w^{in}_{\tau}")
# Each leg signed so a round trip adds both, as H2's NIn and NOut do.
LEGS = (r"\mathit{NIn}_{x,t} = \mathit{In}_{x,t} - \mathit{Out}_{x,t} = -\Delta \mathit{Reserve}_{x,t},\ "
        r"\mathit{NOut}_{x,t} = -\mathit{NIn}_{x,t}, \qquad \mathit{NSell}_{x,t} = -\mathit{NetSide}_{x,t},\ "
        r"\mathit{NBuy}_{x,t} = -\mathit{NSell}_{x,t}")
# Each leg in won at its own KRW price, so no price ratio between them.
# slides_dollar's names for the same flows: NetBuy is NetSide and NBuy, NetSell and NetOut their negatives.
NETBUY = r"\mathit{NetBuy}_{i,t} = " + TRADED_INIT
LEGS_NET = (r"\mathit{NetIn}_{x,t} = \mathit{In}_{x,t} - \mathit{Out}_{x,t} = -\Delta \mathit{Reserve}_{x,t},\ "
            r"\mathit{NetOut}_{x,t} = -\mathit{NetIn}_{x,t}, \qquad "
            r"\mathit{NetSell}_{x,t} = -\mathit{NetBuy}_{x,t}")
ARBFLOW = (r"\mathit{ArbFlow}^{\Delta \mathit{Reserve}}_{j,t} = \frac{\mathit{NIn}^{KRW}_{i,t} + "
           r"\mathit{NOut}^{KRW}_{j,t}}{2}, \qquad \mathit{ArbFlow}^{\mathit{NetSide}}_{j,t} = "
           r"\frac{\mathit{NSell}^{KRW}_{i,t} + \mathit{NBuy}^{KRW}_{j,t}}{2}")
