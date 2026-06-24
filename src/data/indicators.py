"""Feature engineering helpers for OHLCV, sentiment, and merged datasets."""

from __future__ import annotations

import numpy as np
import pandas as pd


def _ensure_timestamp(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy sorted by timestamp when available."""
    out = df.copy()
    if "timestamp" in out.columns:
        out["timestamp"] = pd.to_datetime(out["timestamp"], utc=True, errors="coerce")
        out = out.dropna(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
    return out


def _rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0).rolling(period).mean()
    loss = (-delta.clip(upper=0)).rolling(period).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def _true_range(df: pd.DataFrame) -> pd.Series:
    prev_close = df["close"].shift(1)
    high_low = df["high"] - df["low"]
    high_close = (df["high"] - prev_close).abs()
    low_close = (df["low"] - prev_close).abs()
    return pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)


def build_ohlcv_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Engineer OHLCV technical indicators."""
    out = _ensure_timestamp(df)
    if out.empty:
        return out

    for column in ["open", "high", "low", "close", "volume"]:
        if column in out.columns:
            out[column] = pd.to_numeric(out[column], errors="coerce")

    base = out["open"].replace(0, np.nan)
    close = out["close"]
    volume = out["volume"] if "volume" in out.columns else pd.Series(index=out.index, dtype=float)

    out["hl_range"] = (out["high"] - out["low"]) / base
    out["co_change"] = (out["close"] - out["open"]) / base
    out["body_size"] = (out["close"] - out["open"]).abs() / base
    out["upper_wick"] = (out["high"] - out[["open", "close"]].max(axis=1)) / base
    out["lower_wick"] = (out[["open", "close"]].min(axis=1) - out["low"]) / base
    out["return_1"] = close.pct_change()
    out["log_return"] = np.log(close / close.shift(1))
    out["momentum_3"] = close.diff(3)
    out["sma_5"] = close.rolling(5).mean()
    out["sma_20"] = close.rolling(20).mean()
    out["ema_12"] = close.ewm(span=12, adjust=False).mean()
    out["ema_26"] = close.ewm(span=26, adjust=False).mean()
    out["volatility_20"] = out["return_1"].rolling(20).std()
    out["rolling_mean_20"] = close.rolling(20).mean()
    out["rolling_std_20"] = close.rolling(20).std()
    out["zscore_close_20"] = (close - out["rolling_mean_20"]) / out["rolling_std_20"].replace(0, np.nan)
    out["rsi_14"] = _rsi(close, 14)
    out["atr_14"] = _true_range(out).rolling(14).mean()
    out["volume_change"] = volume.pct_change()
    out["volume_sma_20"] = volume.rolling(20).mean()
    out["volume_zscore_20"] = (volume - out["volume_sma_20"]) / volume.rolling(20).std().replace(0, np.nan)
    out["candle_direction"] = np.sign(out["close"] - out["open"])

    return out.dropna(subset=["sma_20", "atr_14"]).reset_index(drop=True)


def build_sentiment_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Engineer sentiment indicators from 4H aggregated sentiment data."""
    out = _ensure_timestamp(df)
    if out.empty:
        return out

    if "sentiment_score" not in out.columns:
        out["sentiment_score"] = 0.0
    if "sentiment_source_count" not in out.columns:
        out["sentiment_source_count"] = 0

    out["sentiment_score"] = pd.to_numeric(out["sentiment_score"], errors="coerce").fillna(0.0)
    out["sentiment_source_count"] = pd.to_numeric(out["sentiment_source_count"], errors="coerce").fillna(0.0)

    out["sentiment_abs"] = out["sentiment_score"].abs()
    out["sentiment_diff_1"] = out["sentiment_score"].diff()
    out["sentiment_ma_3"] = out["sentiment_score"].rolling(3).mean()
    out["sentiment_ma_12"] = out["sentiment_score"].rolling(12).mean()
    out["sentiment_std_12"] = out["sentiment_score"].rolling(12).std()
    out["sentiment_zscore_12"] = (
        (out["sentiment_score"] - out["sentiment_ma_12"]) / out["sentiment_std_12"].replace(0, np.nan)
    )
    out["sentiment_source_ma_12"] = out["sentiment_source_count"].rolling(12).mean()
    out["sentiment_source_zscore_12"] = (
        (out["sentiment_source_count"] - out["sentiment_source_ma_12"]) /
        out["sentiment_source_count"].rolling(12).std().replace(0, np.nan)
    )
    out["sentiment_spike"] = (
        (out["sentiment_score"].abs() >= 0.75) & (out["sentiment_source_count"] > 0)
    ).astype(int)

    return out.dropna(subset=["sentiment_ma_12"]).reset_index(drop=True)


def merge_ohlcv_and_sentiment(
    ohlcv_df: pd.DataFrame,
    sentiment_df: pd.DataFrame,
    fill_missing_sentiment: bool = True,
) -> pd.DataFrame:
    """Merge OHLCV and sentiment on timestamp and add cross-dataset indicators."""
    left = build_ohlcv_indicators(ohlcv_df)
    right = build_sentiment_indicators(sentiment_df)

    if left.empty:
        return left
    if right.empty:
        merged = left.copy()
        merged["sentiment_score"] = 0.0
        merged["sentiment_source_count"] = 0
    else:
        merged = pd.merge_asof(
            left.sort_values("timestamp"),
            right.sort_values("timestamp"),
            on="timestamp",
            direction="nearest",
            tolerance=pd.Timedelta("2H"),
        )

    if fill_missing_sentiment:
        merged["sentiment_score"] = merged.get("sentiment_score", 0).fillna(0.0)
        merged["sentiment_source_count"] = merged.get("sentiment_source_count", 0).fillna(0)

    merged["sentiment_score"] = pd.to_numeric(merged["sentiment_score"], errors="coerce").fillna(0.0)
    merged["sentiment_source_count"] = pd.to_numeric(merged["sentiment_source_count"], errors="coerce").fillna(0)

    if "return_1" not in merged.columns:
        merged["return_1"] = merged["close"].pct_change()

    merged["sentiment_alignment"] = np.sign(merged["sentiment_score"]) * np.sign(merged["return_1"].fillna(0))
    merged["sentiment_price_divergence"] = np.where(
        merged["sentiment_alignment"] < 0,
        1,
        0,
    )
    merged["sentiment_intensity"] = merged["sentiment_score"].abs() * merged["sentiment_source_count"].clip(lower=1)
    merged["price_sentiment_ratio"] = merged["return_1"].abs() / (
        merged["sentiment_score"].abs().replace(0, np.nan)
    )

    return merged.reset_index(drop=True)

