
# SA-LSTM-AE: Sentiment-Gated LSTM Autoencoder for XLK Anomaly Detection

> **Research Proposal — CSM373 Research Methods & IT Project | KNUST 2026**
> *ML Research Track · Finance Sector · Q1 Journal Publication Target*

---

## Overview

**SA-LSTM-AE** is a novel deep learning architecture that fabricates a **sentiment-gated attention layer** on top of a standard LSTM Autoencoder. The sentiment gate dynamically modulates the encoder's temporal reconstruction weights using **FinBERT-derived social sentiment scores** collected from Telegram and X (Twitter) financial communities — enabling the model to distinguish genuine price volatility from sentiment-decoupled anomalous/manipulated price patterns in the **XLK Technology Select Sector SPDR ETF**.

---

## Research Identity

| Item | Detail |
|---|---|
| **Model Name** | SA-LSTM-AE (Sentiment-Aware LSTM Autoencoder) |
| **Task** | Anomalous price pattern detection |
| **Instrument** | XLK Technology ETF (4H candles) |
| **Data Source 1** | MT5 OHLCV via MetaTrader5 Python API (public) |
| **Data Source 2** | FinBERT-labelled Telegram/X sentiment (primary) |
| **Dataset Tier** | HYBRID (Public + Primary Field Data) |
| **Engineering Op** | FABRICATE — sentiment-gated attention layer |
| **Theory** | Market Microstructure Theory + Sentiment-Driven Price Discovery |
| **Institution** | KNUST, Kumasi, Ghana |

---

## Architecture

```
MT5 OHLCV (4H)          Telegram/X Posts
      │                        │
      ▼                        ▼
 Feature Engineering      FinBERT Labelling
 (OHLCV + tech           (bullish/bearish/
  indicators)             neutral per period)
      │                        │
      └──────────┬─────────────┘
                 ▼
     ┌─────────────────────┐
     │   LSTM Encoder      │
     │  + Sentiment-Gated  │  ← FABRICATED LAYER (novelty)
     │    Attention Layer  │
     └─────────┬───────────┘
               ▼
     ┌─────────────────────┐
     │   LSTM Decoder      │
     └─────────┬───────────┘
               ▼
     Reconstruction Error Score
               ▼
     Anomaly / Normal Classification
```

---

## Baseline Models (Scientific Controls)

| Model | Type | Role |
|---|---|---|
| Vanilla LSTM-AE | Deep learning | Primary scientific control |
| Isolation Forest | Classical ML | Baseline 1 |
| One-Class SVM | Classical ML | Baseline 2 |
| Local Outlier Factor (LOF) | Classical ML | Baseline 3 |

---

## Repository Structure

```
sa-lstm-ae-xlk-anomaly/
│
├── data/
│   ├── raw/                  # Raw MT5 OHLCV exports (not committed — see .gitignore)
│   ├── sentiment/            # FinBERT-labelled sentiment scores
│   └── processed/            # Cleaned, merged, normalised datasets
│
├── notebooks/
│   ├── 01_data_collection.ipynb       # MT5 OHLCV + sentiment scraping
│   ├── 02_preprocessing.ipynb         # Cleaning, feature engineering, merging
│   ├── 03_baseline_locked.ipynb       # Phase 1: locked baseline runs (DO NOT MODIFY)
│   ├── 04_sa_lstm_ae_training.ipynb   # Phase 2: SA-LSTM-AE engineering + training
│   └── 05_evaluation.ipynb            # Phase 3: comparison table + significance tests
│
├── src/
│   ├── models/
│   │   ├── sa_lstm_ae.py              # SA-LSTM-AE architecture (sentiment-gated layer)
│   │   ├── lstm_ae_baseline.py        # Vanilla LSTM-AE (scientific control)
│   │   └── classical_baselines.py    # Isolation Forest, One-Class SVM, LOF
│   ├── data/
│   │   ├── mt5_collector.py           # MT5 OHLCV data pipeline
│   │   └── sentiment_pipeline.py      # FinBERT labelling pipeline
│   └── evaluation/
│       └── metrics.py                 # AUC-PR, Macro F1, Wilcoxon test, SHAP
│
├── results/
│   ├── baseline_metrics.json          # Locked baseline results (immutable)
│   └── comparison_table.csv           # Final baseline vs SA-LSTM-AE table
│
├── requirements.txt
├── .gitignore
├── LICENSE
└── README.md
```

---

## Reproducibility

```python
# Fixed random seed — never change between runs
SEED = 42

import random, numpy as np, torch
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
```

**Data splits:** 70% train / 10% validation / 20% test (temporal split — no shuffling across time)
**Evaluation:** 5-fold time-series cross-validation + Wilcoxon signed-rank significance test
**Baseline lock:** Baseline model metrics saved to `results/baseline_metrics.json` before any engineering begins — never modified after locking.

---

## Planned Evaluation Metrics

| Metric | Justification |
|---|---|
| AUC-PR | Primary metric — imbalanced anomaly detection |
| AUC-ROC | Secondary comparative metric |
| Macro F1 | Multi-class performance across anomaly types |
| Precision / Recall | False positive / false negative tradeoff |
| Wilcoxon p-value | Statistical significance of SA-LSTM-AE vs baseline |
| Effect size (δ) | Magnitude of improvement beyond significance |
| SHAP values | Explainability of sentiment gate contributions |

---

## Ethics & Data

- MT5 OHLCV data: publicly available market data, no personal data involved
- Social sentiment data: publicly posted content on Telegram/X; no private messages collected
- Ethics clearance: Applied to **KNUST CHRPE** (Committee on Human Research, Publications and Ethics)
- All data anonymised before storage; no user identifiers retained
- Ghana Data Protection Act (2012) compliance confirmed

---

## Installation

```bash
git clone https://github.com/[yourusername]/sa-lstm-ae-xlk-anomaly.git
cd sa-lstm-ae-xlk-anomaly
pip install -r requirements.txt
```

---

## Citation

> [Your Name] (2026). *SA-LSTM-AE: A Fabricated Sentiment-Gated LSTM Autoencoder for Anomalous Price Pattern Detection in the XLK Technology ETF*. KNUST CSM373 Research Proposal. GitHub: https://github.com/[yourusername]/sa-lstm-ae-xlk-anomaly

---

## Status

- [x] Research proposal drafted
- [x] Repository initialised
- [ ] Ethics clearance submitted (KNUST CHRPE)
- [ ] MT5 data collection pipeline
- [ ] FinBERT sentiment labelling pipeline
- [ ] Baseline models locked
- [ ] SA-LSTM-AE implementation
- [ ] Evaluation & comparison table
- [ ] Paper submission

---

*CSM373 Research Methods & IT Project · KNUST · 2026*
