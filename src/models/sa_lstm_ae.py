"""SA-LSTM-AE: Sentiment-Aware LSTM Autoencoder."""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

import config


class SentimentGatedAttention:
    """Lightweight sentiment gate used by the fabricated SA-LSTM-AE."""

    def __init__(self, hidden_size: int):
        self.hidden_size = hidden_size

    def forward(self, latent: np.ndarray, sentiment_scores: np.ndarray) -> np.ndarray:
        gate = np.asarray(sentiment_scores, dtype=float)
        gate = np.clip((gate + 1.0) / 2.0, 0.0, 1.0)
        if gate.ndim == 2:
            gate = gate[..., np.newaxis]
        return np.asarray(latent, dtype=float) * gate


class SA_LSTM_AE:
    """Import-safe placeholder model exposing the expected API."""

    def __init__(
        self,
        input_size: int,
        hidden_size: int = config.HIDDEN_SIZE,
        num_layers: int = config.NUM_LAYERS,
    ):
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.sentiment_attention = SentimentGatedAttention(hidden_size)

    def forward(
        self,
        x,
        sentiment_scores: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        x_arr = np.asarray(x, dtype=float)
        latent = x_arr.copy()
        if sentiment_scores is not None:
            latent = self.sentiment_attention.forward(latent, np.asarray(sentiment_scores))
        reconstruction = x_arr.copy()
        return reconstruction, latent

    def anomaly_score(
        self,
        x,
        sentiment_scores: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        reconstruction, _ = self.forward(x, sentiment_scores)
        x_arr = np.asarray(x, dtype=float)
        return np.mean((x_arr - reconstruction) ** 2, axis=-1)
