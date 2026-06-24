"""MT5 OHLCV Data Collector for XLK."""

from __future__ import annotations

from datetime import datetime

import numpy as np
import pandas as pd

import config


np.random.seed(config.SEED)


class MT5Collector:
    """Collects XLK OHLCV data and engineers features."""

    def __init__(self):
        self.symbol = config.INSTRUMENT
        self.start_date = config.START_DATE
        self.end_date = config.END_DATE
        self._mt5_available = False
        self.mt5 = None
        self._try_import_mt5()

    def _try_import_mt5(self) -> None:
        try:
            import MetaTrader5 as mt5  # type: ignore

            self.mt5 = mt5
            self._mt5_available = True
        except ImportError:
            self.mt5 = None
            self._mt5_available = False

    def connect(self) -> bool:
        if not self._mt5_available:
            return False
        return bool(self.mt5.initialize())

    def fetch_ohlcv(self) -> pd.DataFrame:
        if not self._mt5_available:
            return pd.DataFrame(columns=["timestamp", "open", "high", "low", "close", "volume"])

        rates = self.mt5.copy_rates_range(
            self.symbol,
            self.mt5.TIMEFRAME_H4,
            datetime.strptime(self.start_date, "%Y-%m-%d"),
            datetime.strptime(self.end_date, "%Y-%m-%d"),
        )
        if rates is None or len(rates) == 0:
            return pd.DataFrame(columns=["timestamp", "open", "high", "low", "close", "volume"])

        df = pd.DataFrame(rates)
        df["timestamp"] = pd.to_datetime(df["time"], unit="s", utc=True)
        if "tick_volume" in df.columns:
            df = df.rename(columns={"tick_volume": "volume"})
        return df[["timestamp", "open", "high", "low", "close", "volume"]]

    def engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        if df.empty:
            return df

        df["hl_range"] = (df["high"] - df["low"]) / df["open"].replace(0, np.nan)
        df["co_change"] = (df["close"] - df["open"]) / df["open"].replace(0, np.nan)

        try:
            import pandas_ta as ta  # type: ignore

            df["rsi_14"] = ta.rsi(df["close"], length=14)
            df["sma_20"] = ta.sma(df["close"], length=20)
            df["atr_14"] = ta.atr(df["high"], df["low"], df["close"], length=14)
        except ImportError:
            df["rsi_14"] = np.nan
            df["sma_20"] = df["close"].rolling(20).mean()
            df["atr_14"] = (df["high"] - df["low"]).rolling(14).mean()

        return df.dropna(subset=["sma_20", "atr_14"]).reset_index(drop=True)

    def handle_missing_values(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        if df.empty:
            return df

        missing_pct = df.isnull().mean()
        drop_cols = missing_pct[missing_pct > 0.15].index.tolist()
        if drop_cols:
            df = df.drop(columns=drop_cols)

        for col in df.select_dtypes(include=[np.number]).columns:
            if df[col].isnull().any():
                df[col] = df[col].fillna(df[col].median())
        return df

    def collect_and_engineer(self) -> pd.DataFrame:
        self.connect()
        df = self.fetch_ohlcv()
        df = self.engineer_features(df)
        return self.handle_missing_values(df)
