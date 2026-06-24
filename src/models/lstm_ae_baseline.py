"""Vanilla LSTM Autoencoder baseline."""

from __future__ import annotations

from typing import Tuple

import numpy as np

import config


class LSTM_AE_Baseline:
    """Import-safe baseline autoencoder placeholder."""

    def __init__(
        self,
        input_size: int,
        hidden_size: int = config.HIDDEN_SIZE,
        num_layers: int = config.NUM_LAYERS,
    ):
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers

    def forward(self, x) -> Tuple[np.ndarray, np.ndarray]:
        x_arr = np.asarray(x, dtype=float)
        latent = x_arr.copy()
        reconstruction = x_arr.copy()
        return reconstruction, latent

    def anomaly_score(self, x) -> np.ndarray:
        reconstruction, _ = self.forward(x)
        x_arr = np.asarray(x, dtype=float)
        return np.mean((x_arr - reconstruction) ** 2, axis=-1)
