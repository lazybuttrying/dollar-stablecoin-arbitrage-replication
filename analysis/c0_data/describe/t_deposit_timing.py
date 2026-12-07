"""The paper's deposit-timing table (user, 2026-12-06): Upbit's confirmations by crypto (`t_timing`)
and the USDT chains abroad (`t_chain_blocks`) as one table's two panels; the decks keep each apart.

-> output/tables/c0_data/describe/t_deposit_timing_slide
"""
from __future__ import annotations

from analysis.c0_data.describe import t_chain_blocks, t_timing
from core.io.rawdata import group_of
from core.render import tex

if __name__ == "__main__":
    tex.write_tabular([("Panel A. Upbit, by crypto", t_timing.table()),
                       ("Panel B. Exchanges abroad, by USDT chain", t_chain_blocks.table())],
                      "t_deposit_timing_slide", group=group_of(__file__), header_once=True)
