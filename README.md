# SA-LSTM-AE XLK Anomaly Detection

Repository for the SA-LSTM-AE research project on anomalous price pattern detection in XLK using hybrid OHLCV and sentiment features.

## Structure

- `data/`: raw, sentiment, and processed datasets
- `notebooks/`: project notebooks for collection, preprocessing, baseline training, SA-LSTM-AE training, and evaluation
- `src/`: reusable Python modules for data, models, and evaluation
- `results/`: locked baseline metrics and comparison outputs

## Reproducibility

- Python 3.10+
- Fixed seed: `42`
- Temporal split: `70/10/20`

## Environment Variables

Create a local `.env` file with your X developer credentials:

- `X_BEARER_TOKEN`
- `X_CONSUMER_KEY`
- `X_CONSUMER_SECRET`

The sentiment pipeline currently uses `X_BEARER_TOKEN` for X API access. The consumer key and secret are reserved for future authenticated workflows.
