import sys
from pathlib import Path

import pandas as pd
import torch
import yfinance as yf

from model import Kronos, KronosPredictor, KronosTokenizer
from forecast_all import (
    chart_filename,
    classify_signal,
    fetch_usd_to_eur_rate,
    friendly,
    load_config,
    remove_old_charts,
    render_forecast_chart,
    sample_paths,
    seed_for_ticker,
)


def main():
    ticker = sys.argv[1] if len(sys.argv) > 1 else "BTC-USD"
    daily = len(sys.argv) > 2 and sys.argv[2].lower() == "daily"
    config = load_config()
    fc = config["forecast"]
    lookback = fc["lookback"]
    commodity_tickers = {"GC=F", "SI=F", "CL=F", "NG=F", "HG=F"}
    if not daily:
        pred_len = fc["pred_len_hourly"]
    elif ticker in commodity_tickers:
        pred_len = fc["pred_len_commodity"]
    else:
        pred_len = fc["pred_len_stock"]
    interval, period, step = (
        ("1d", "3y", pd.offsets.BDay(1))
        if daily
        else ("1h", "3mo", pd.Timedelta(hours=1))
    )

    # 1. Pull enough candles for model context and a three-month chart.
    print(f"Downloading candles for {ticker}...")
    raw = yf.download(ticker, period=period, interval=interval, progress=False, auto_adjust=False)
    if raw.empty:
        raise RuntimeError(f"No data returned for {ticker}")
    raw.columns = [c[0].lower() if isinstance(c, tuple) else c.lower() for c in raw.columns]
    price_history = raw[["open", "high", "low", "close", "volume"]].dropna().reset_index()
    price_history = price_history.rename(columns={price_history.columns[0]: "timestamps"})
    price_history["timestamps"] = pd.to_datetime(price_history["timestamps"]).dt.tz_localize(None)
    df = price_history.tail(lookback).reset_index(drop=True)
    chart_cutoff = price_history["timestamps"].iloc[-1] - pd.DateOffset(months=3)
    plot_df = price_history[price_history["timestamps"] >= chart_cutoff].copy()

    # 2. Load the model.
    print("Loading Kronos model...")
    mc = config["model"]
    tokenizer = KronosTokenizer.from_pretrained(mc["tokenizer"])
    model = Kronos.from_pretrained(mc["name"])
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    predictor = KronosPredictor(model, tokenizer, device=device, max_context=mc["max_context"])

    x_ts = df["timestamps"]
    y_ts = pd.Series([x_ts.iloc[-1] + step * (i + 1) for i in range(pred_len)])

    # 3. Sample paths (batched, seeded).
    print(f"Sampling {fc['paths']} forecast paths on {device}...")
    seed_for_ticker(ticker, fc.get("seed"))
    sampled_paths = sample_paths(predictor, df, x_ts, y_ts, pred_len, fc, ticker)
    if len(sampled_paths) < 3:
        raise RuntimeError(f"Only {len(sampled_paths)} paths succeeded for {ticker}")

    closes = pd.DataFrame(sampled_paths, columns=y_ts)
    band = pd.DataFrame({
        "low_5%": closes.quantile(0.05),
        "likely_50%": closes.median(),
        "high_95%": closes.quantile(0.95),
    })
    print("\nForecast Band:")
    print(band.round(2).to_string())

    # 4. Build the shared analyst-style EUR chart.
    usd_to_eur = fetch_usd_to_eur_rate(config)
    start_price = float(df["close"].iloc[-1])
    signal = classify_signal(df["close"], start_price, band, pred_len, fc)
    result = {
        "ticker": ticker,
        "name": friendly(ticker),
        "mode": "daily" if daily else "hourly",
        "pred_len": pred_len,
        "current_price": start_price,
        "median_end": signal["median_end"],
        "pct_change": signal["pct_change"],
        "low_5": float(band["low_5%"].iloc[-1]),
        "high_95": float(band["high_95%"].iloc[-1]),
        "direction": signal["direction"],
        "confidence": signal["confidence"],
    }
    print(
        f"\nSignal: {signal['direction']} {signal['pct_change']:+.2f}% "
        f"(threshold ±{signal['signal_threshold_pct']:.2f}%), "
        f"confidence {signal['confidence']} "
        f"(range {signal['range_vs_history']:.2f}x typical)"
    )

    charts_dir = Path(__file__).parent / "forecasts" / "charts"
    charts_dir.mkdir(parents=True, exist_ok=True)
    chart_path = charts_dir / chart_filename(ticker, result["mode"], pred_len=pred_len)
    remove_old_charts(charts_dir, ticker, chart_path)
    render_forecast_chart(plot_df, y_ts, band, result, chart_path, usd_to_eur)
    print(f"\nSaved chart to: {chart_path}")


if __name__ == "__main__":
    main()
