"""Global configuration for SA-LSTM-AE project.
All experiments must use these settings for reproducibility.
"""

# Reproducibility
SEED = 42

# Data
INSTRUMENT = "XLK"
TIMEFRAME = "4H"
START_DATE = "2022-01-01"
END_DATE = "2026-06-24"
TRAIN_RATIO = 0.70
VAL_RATIO = 0.10
TEST_RATIO = 0.20
SPLIT_METHOD = "temporal"

# Features
OHLCV_FEATURES = ["open", "high", "low", "close", "volume"]
ENGINEERED_FEATURES = [
    "hl_range",
    "co_change",
    "rsi_14",
    "sma_20",
    "atr_14",
]
SENTIMENT_FEATURES = [
    "sentiment_score",
    "sentiment_source_count",
]
ALL_FEATURES = OHLCV_FEATURES + ENGINEERED_FEATURES + SENTIMENT_FEATURES

# Anomaly Labels
ANOMALY_TYPES = {
    0: "normal",
    1: "sentiment_divergence",
    2: "volume_anomaly",
    3: "volatility_spike",
}
ANOMALY_CONTAMINATION = 0.025

# SA-LSTM-AE Architecture
HIDDEN_SIZE = 64
NUM_LAYERS = 2
SEQUENCE_LENGTH = 20
BATCH_SIZE = 32
LEARNING_RATE = 0.001
EPOCHS = 100
DROPOUT = 0.2
OPTIMIZER = "Adam"
LOSS_FUNCTION = "MSE"
EARLY_STOPPING_PATIENCE = 10

# Evaluation
PRIMARY_METRIC = "AUC_PR"
METRICS = [
    "AUC_PR",
    "AUC_ROC",
    "Macro_F1",
    "Precision",
    "Recall",
    "Training_Time_s",
    "Model_Size_MB",
]
SIGNIFICANCE_TEST = "Wilcoxon"
EFFECT_SIZE = "delta"
CV_FOLDS = 5

# Paths
RAW_DATA_PATH = "data/raw/"
SENTIMENT_DATA_PATH = "data/sentiment/"
PROCESSED_DATA_PATH = "data/processed/"
RESULTS_PATH = "results/"
BASELINE_METRICS_PATH = "results/baseline_metrics.json"
COMPARISON_TABLE_PATH = "results/comparison_table.csv"
