# Dollar Stablecoin and Arbitrage under Capital Controls: replication

The paper's code, the panels its regressions are estimated on, and its tables and figures.
`replicate.py` re-estimates nine of the paper's tables from those panels and checks each against
the paper's, line by line.

## Run it on Windows

1. Install Python 3.13 from <https://www.python.org/downloads/> and tick "Add python.exe to PATH".
2. Download this repository (Code, then Download ZIP) and unzip it.
3. Double-click `replicate.bat`.

The first run creates a local environment in `.venv`, installs `requirements.txt`, and downloads
the gold panels (299 MB) from this repository's
[v1.1 release](https://github.com/lazybuttrying/dollar-stablecoin-arbitrage-replication/releases/tag/v1.1).
The tables themselves take about 15 seconds and under 1 GB of memory. A successful run ends with nine
lines starting with `same`; a table that differs prints `DIFFERS` and its differing lines, and the
script exits with code 1.

From a terminal instead, on Windows:

    py -3.13 -m venv .venv
    .venv\Scripts\python -m pip install -r requirements.txt
    .venv\Scripts\python replicate.py

On macOS or Linux, the same with `python3.13 -m venv .venv` and `.venv/bin/python`.

## What is re-estimated

| Paper | Table | File under `results/tables/` | Gold panel |
|---|---|---|---|
| Table 2 | Order flow correlations at Upbit | `c3_border/flows/t_netside_corr_slide.tex` | `upbit_netbuy_daily` |
| Table 4 | Lagged order flow at Upbit and the kimchi premium | `c3_border/close/t_target_legs_kimchi_regime_slide.tex` | `upbit_kimchi_10min` |
| Table 5 | Lagged deposits into Upbit and the dollar premium | `c3_border/close/t_target_legs_dollar_regime_sd_slide.tex` | `upbit_dollar_10min` |
| Table 6 | Lagged USDT order flow and the dollar premium | `c3_border/close/t_target_legs_dollar_netside_books_slide.tex` | `upbit_netside_10min`, `coinbase_netside_10min` |
| Table 7 | The bitcoin and dollar premia across fiat currencies | `c3_border/close/t_dollar_share_slide.tex` | `dollar_share_10min` |
| Table 9 | Lagged USDT deposits and the dollar premium, by exchange | `c3_border/close/t_target_legs_dollar_netside_exchange_slide.tex` | `exchange_10min` |
| Table A8 | Lagged gross transfers and the dollar premium | `c3_border/close/t_target_legs_dollar_regime_inflow_slide.tex` | `upbit_gross_10min` |
| Table A10 | Lagged gross transfers, by exchange | `c3_border/close/t_target_legs_dollar_netside_exchange_inflow_slide.tex` | `exchange_gross_10min` |
| Table A11 | Upbit's regressions with the lagged premium | `c3_border/close/t_target_legs_level_slide.tex` | `upbit_kimchi_10min`, `upbit_dollar_10min` |

Tables 5, 7 and 9 also read four numbers computed from the raw data, in `data/reference.json`:
Table 5's SD row, Table 7's capital control and exchange counts, and Table 9's column order (the
exchanges by mean daily volume). `build_reference.py` computed them.

## What ships as computed

The paper's other tables (3, 8, A1-A3, A5, A7, A9) and its figures (`results/figures/`) need the
raw exchange and on-chain data, which this repository does not redistribute. Tables 1, A4 and A6
are written by hand in the paper. Their runners are here under `analysis/`, unchanged, and run
with that data under a `rawdata/` folder beside this one, or one named by the `KP_RAWDATA`
environment variable.

| Paper | Runner |
|---|---|
| Tables 3, 4 | `analysis/c3_border/close/t_target_legs_kimchi_regime.py` |
| Tables 5, A7, A8 | `analysis/c3_border/close/t_target_legs_dollar_regime.py` |
| Table 6 | `analysis/c3_border/close/t_target_legs_dollar_netside.py` |
| Table 7 | `analysis/c3_border/close/t_dollar_share.py` |
| Tables 8, 9, A9, A10 | `analysis/c3_border/close/t_target_legs_dollar_netside_exchange.py` |
| Table A11 | `analysis/c3_border/close/t_target_legs_level.py` |
| Table 2 | `analysis/c3_border/flows/t_netside_premium_corr.py` |
| Tables A1, A2, A3, A5 | `analysis/c0_data/describe/t_usdt_chains.py`, `t_timing.py`, `t_chain_blocks.py`, `t_foreign_access.py` |
| Figure 1 | `analysis/slides/context/f_fiat_premium.py` |
| Figure 2 | `analysis/slides/context/f_flows_netside.py` |
| Figures 3, A1, A2 | `analysis/c3_border/close/f_dollar_corr.py`, `f_capital_control.py`, `f_btc_corr_2017.py` |
| Figure A3 | `analysis/c3_border/flows/f_venue_share.py` |

The figure runners also need `matplotlib==3.10.9` and `adjustText==1.4.0`, and
`build_reference.py` needs `openpyxl`.

## The gold panels

`analysis/c0_data/gold/g_panels.py` builds them from the raw data, each with the call its table's
runner makes, and writes `manifest.json` beside them with each panel's rows, span and columns.

| Panel | Rows | What |
|---|---|---|
| `upbit_netbuy_daily` | daily | each crypto's daily NetBuy in BTC at Upbit, beside the kimchi premium |
| `upbit_kimchi_10min` | 10-minute | the kimchi premium's design: its change, lags and controls, each crypto's NetBuy |
| `upbit_dollar_10min` | 10-minute | the dollar premium's design at Upbit, each crypto's NetIn |
| `upbit_gross_10min` | 10-minute | the same beside each crypto's deposits (In) and withdrawals (Out) |
| `upbit_netside_10min` | 10-minute | the dollar premium's design on Upbit's USDT/KRW book, USDT's NetSell and NetIn |
| `coinbase_netside_10min` | 10-minute | the same on Coinbase's USDT/USD book |
| `dollar_share_10min` | 10-minute | each currency's bitcoin and dollar premia, in bp |
| `exchange_10min` | 10-minute | each exchange's dollar premium design on its USDT NetIn |
| `exchange_gross_10min` | 10-minute | the same beside each exchange's USDT In and Out |
| `exchange_fx_open_10min` | 10-minute | the same, on the intervals the FX rate prints in (not used by the paper) |
