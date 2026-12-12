# Predictive Price Forecasting

## Application and upstream model

This repository maintains the forecasting application: Yahoo data ingestion,
multi-asset orchestration, EUR charts and email delivery. It is separate from
the research fork [Toro1401/Kronos](https://github.com/Toro1401/Kronos), whose
upstream is [shiyu-coder/Kronos](https://github.com/shiyu-coder/Kronos).

The model source snapshot was compared with upstream revision
`67b630e67f6a18c9e9be918d9b4337c960db1e9a`. All three model source files match
after normalizing line endings and trailing whitespace. Provenance and local
integrity hashes are recorded in [upstream-model.json](upstream-model.json).
Model weights are separate Hugging Face assets; their revisions are not pinned
by this source manifest.

Run the lightweight integrity check without PyTorch, downloads or email:

```text
python -B scripts/verify_model_provenance.py
```

This verifies the recorded local snapshot, not current upstream freshness or
forecast accuracy. To update the model, compare a specific upstream commit,
review the model delta, run compatibility checks and then update the manifest.
Do not replace this application wholesale with the research fork: its examples,
fine-tuning tools and web UI do not include this newsletter workflow.

This project generates daily forecasts for selected market tickers using [Kronos](https://github.com/shiyu-coder/Kronos). The authors describe it as the first open-source foundation model for financial candlestick data.

## What This Does

The daily run starts after the U.S. market close.

1. Downloads the latest prices for your tracked assets from Yahoo Finance.
2. Runs Kronos-base (102.3M parameters) to sample 20 possible price paths per asset.
3. Reports the median path and the range from the 5th to the 95th percentile.
4. Emails a market overview, notes on each asset, and a table of signals.
5. Replaces each asset’s three-month EUR chart in `forecasts/charts/`. The email includes both USD and EUR.

GitHub Actions runs the full workflow, so your PC can be off.

## How the Model Works

Kronos is a pattern-matching model trained on more than 12 billion candlestick records from over 45 exchanges. It uses historical price and volume patterns to make forecasts. It does not trade or read news, social media, or order books.

Kronos takes recent candles (open, high, low, close, and volume) and predicts the next ones from patterns it learned during training. The project uses percentiles from 20 sampled paths to show how much the model’s forecasts vary.

| What it does                    | What it does NOT do            |
|---------------------------------|--------------------------------|
| Recognizes chart patterns       | Read news or sentiment         |
| Predicts next candles from OHLCV| Search the internet            |
| Gives a probabilistic range     | Understand fundamentals        |
| Run on CPU or GPU               | Guarantee any outcome          |

> **Paper:** [arxiv.org/abs/2508.02739](https://arxiv.org/abs/2508.02739) (AAAI 2026)  
> **Original repo:** [github.com/shiyu-coder/Kronos](https://github.com/shiyu-coder/Kronos)  
> **Models:** [huggingface.co/NeoQuasar](https://huggingface.co/NeoQuasar)

## Available Models

| Model        | Params  | Context (candles) | Notes                         |
|--------------|---------|-------------------|-------------------------------|
| Kronos-mini  | 4.1M    | 2048              | Fastest, good for experiments |
| Kronos-small | 24.7M   | 512               | Good balance                  |
| **Kronos-base** | **102.3M** | **512**       | **Used in this project**      |

## Quick Start

### Prerequisites

- Python 3.12. The pinned pandas 2.2.2 does not build on Python 3.14.
- **git**
- ~2 GB disk space (PyTorch + model weights)
- GPU optional (RTX 5070 runs 10 tickers in ~65s; CPU takes ~10min)

### Local Setup

```bash
# 1. Clone and enter the repo
git clone https://github.com/Toro1401/Predictive-Price-Forecasting.git
cd Predictive-Price-Forecasting

# 2. Create a Python 3.12 virtual environment
# Using uv (recommended):
uv venv --python 3.12 .venv
# Or using venv:
python3.12 -m venv .venv

# 3. Activate
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

# 4. Install dependencies
pip install -r requirements.txt
# For GPU (NVIDIA):
pip install torch --index-url https://download.pytorch.org/whl/cu128
```

### Run a Forecast

```bash
# Single ticker (original simple script)
python forecast.py BTC-USD              # Crypto: next 24 hours
python forecast.py AAPL daily           # Stocks: next 5 trading days

# Multi-ticker system with newsletter
python forecast_all.py --all            # All active tickers
python forecast_all.py --crypto         # Just crypto
python forecast_all.py --stocks         # Just stocks
python forecast_all.py --all --email    # Run + send email newsletter
python forecast_all.py --all --include-closed  # Also forecast stocks/gold on weekends
```

On Saturday and Sunday (New York time) stocks and commodities have no new daily
candle, so they are skipped and listed as "market closed" in the email; crypto
still runs. US market holidays are not skipped, but every row in the email shows
the date of its latest candle ("data to ...").

`forecast_all.py` exits with a non-zero code when no ticker could be forecast or
when a requested email could not be built or sent, so the GitHub Actions run is
marked as failed and GitHub notifies you. Tickers that fail individually are
listed in the email instead.

## Email Newsletter Setup (Gmail)

1. Enable **2-Step Verification** on your Google account
2. Go to [myaccount.google.com/apppasswords](https://myaccount.google.com/apppasswords)
3. Generate an App Password (name it "Kronos")
4. Set it as environment variables rather than in `forecast_config.json`, which
   is tracked by git. Non-empty `KRONOS_EMAIL_*` variables override the JSON file.

```powershell
# Windows PowerShell (current session)
$env:KRONOS_EMAIL_SENDER = "your.email@gmail.com"
$env:KRONOS_EMAIL_PASSWORD = "your_app_password"
$env:KRONOS_EMAIL_RECIPIENT = "your.email@gmail.com"
```

```bash
# macOS/Linux
export KRONOS_EMAIL_SENDER="your.email@gmail.com"
export KRONOS_EMAIL_PASSWORD="your_app_password"
export KRONOS_EMAIL_RECIPIENT="your.email@gmail.com"
```

The run refuses to send while the password is still the placeholder.

## Cloud Deployment (GitHub Actions)

GitHub Actions runs the forecast every day at **23:30 Europe/Rome**. The local run time stays the same through daylight saving changes.

### Setup

1. Push this repo to GitHub (private recommended)
2. Go to **Settings > Secrets and variables > Actions**
3. Add the three secrets below.
   - `KRONOS_EMAIL_SENDER` for your Gmail address
   - `KRONOS_EMAIL_PASSWORD` for your Gmail App Password
   - `KRONOS_EMAIL_RECIPIENT` for the recipient address or a comma-separated list such as `user1@gmail.com, user2@gmail.com`
4. The workflow will run daily automatically. You can also trigger it manually from the **Actions** tab.

The newsletter contains an **Open Charts & Artifacts** link to the exact workflow run. After the run completes, download the named `forecasts-*` artifact to access `forecasts/charts/`. A private repository requires GitHub sign-in.

## Ticker Configuration

Edit `forecast_config.json` to customize which assets to track. Tickers are organized by category and can be toggled active/inactive.

### Currently Active

| Category       | Tickers                                      |
|----------------|----------------------------------------------|
| **Crypto**     | BTC-USD, ETH-USD                             |
| **Magnificent 7** | AAPL, MSFT, AMZN, NVDA, GOOGL, META, TSLA |
| **Commodities**| GC=F (Gold)                                  |

### Available (Inactive) Categories

`forecast_config.json` lists inactive stocks by sector. To activate a group, move it from `inactive_clusters` to the active section.

- **AI & Semiconductors** -- AMD, INTC, AVGO, QCOM, ARM, MRVL, MU, TSM, ASML, AMAT, LRCX, KLAC, SNPS, CDNS
- **Energy** -- XOM, CVX, COP, SLB, EOG, OXY, MPC, VLO, PSX, LNG
- **Power & Renewables** -- NEE, CEG, VST, ENPH, FSLR
- **Telecommunications** -- T, VZ, TMUS, CMCSA, CHTR, AMX
- **People Transportation** -- DAL, UAL, AAL, LUV, JBLU, UBER, LYFT
- **Logistics Transportation** -- UPS, FDX, FDXF, UNP, CSX, JBHT, ODFL, XPO, RXO, CHRW, EXPD, GXO, MATX
- **Industrials & Aerospace** -- CAT, DE, HON, GE, MMM, RTX, LMT, BA, NOC
- **Gaming & Entertainment** -- TTWO, RBLX, U, NFLX, DIS, WBD, PSKY, SONY
- **Finance & Banking** -- JPM, GS, MS, BAC, WFC, C, BLK, SCHW, AXP, V, MA, BRK-B
- **Healthcare & Pharma** -- JNJ, UNH, PFE, ABBV, LLY, MRK, TMO, ABT, AMGN, GILD
- **Retail & Consumer** -- WMT, COST, TGT, HD, LOW, NKE, SBUX, MCD, PG, KO

All categories in this section contain stocks only and remain inactive until explicitly moved into the top-level `tickers` object.

## Tuning Parameters

| Setting     | Default | What to try                                      |
|-------------|---------|--------------------------------------------------|
| `paths`     | 20      | 50+ for smoother bands (slower)                  |
| `lookback`  | 400     | Keep <= 512 for small/base models                |
| `pred_len`  | 24h crypto / 5d stocks / 20d commodities | Shorter = more reliable; band widens fast |
| `T`         | 1.0     | Lower = tighter, more conservative paths         |
| `top_p`     | 0.9     | Lower = less diverse sampling                    |
| `batch_size`| 20      | Paths sampled per model call; lower it if you run out of memory |
| `seed`      | 42      | Same data + same seed = same paths; `null` for fresh randomness |
| `signal_threshold_sigma` | 0.25 | Median move needed for Bullish/Bearish, in typical moves for the horizon (min 0.3%) |
| `confidence_ratio_high` / `_medium` | 0.75 / 1.25 | Model 90% range ÷ typical 90% range below which confidence is High / Medium |
| Model       | base    | `Kronos-mini` for speed, `Kronos-base` for accuracy |

### How signals are classified

A "typical move" is the asset's own volatility over the forecast horizon:
the standard deviation of log returns in the lookback window × √(horizon).
This makes 24 hours of Bitcoin, 5 days of Apple and 20 days of gold comparable.

- **Direction**: Bullish or Bearish when the median forecast moves more than
  `signal_threshold_sigma` typical moves (never less than 0.3%), otherwise Neutral.
- **Confidence**: the model's 90% range compared with the asset's typical 90% range
  (2 × 1.645 typical moves). Below 0.75× is High, below 1.25× is Medium, otherwise Low.

These thresholds are starting points. Compare a few weeks of forecasts with actual
prices before relying on them.

## Project Structure

```
.
├── model/                  # Kronos model code (from original repo)
│   ├── __init__.py
│   ├── kronos.py
│   └── module.py
├── forecasts/
│   └── charts/             # Three-month EUR charts; older same-ticker chart deleted
├── .github/
│   └── workflows/
│       └── daily_forecast.yml   # GitHub Actions daily cron job
├── forecast.py             # Simple single-ticker forecast script
├── forecast_all.py         # Multi-ticker system with newsletter email
├── forecast_config.json    # Ticker lists, email settings, model params
├── requirements.txt        # Python dependencies
├── LICENSE                 # MIT License
└── README.md               # This file
```

## Important Disclaimers

- The forecasts are for research and do not constitute financial advice. The authors describe the pipeline as "not a production-ready quantitative trading system."
- The band summarizes the sampled paths. Actual prices can fall outside it, so use it alongside your own analysis.
- If you want to test a strategy, paper-trade first and compare a few weeks of daily forecasts with actual prices.
- The model uses historical price patterns. It does not account for news, earnings, or changes in regulation.

## Credits

- **Kronos Model:** [shiyu-coder/Kronos](https://github.com/shiyu-coder/Kronos) (AAAI 2026)
- **Paper:** [arxiv.org/abs/2508.02739](https://arxiv.org/abs/2508.02739)
- **Models:** [huggingface.co/NeoQuasar](https://huggingface.co/NeoQuasar)
- **Live Demo:** [shiyu-coder.github.io/Kronos-demo](https://shiyu-coder.github.io/Kronos-demo/)

Licensed under MIT.
