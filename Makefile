.RECIPEPREFIX := >
.PHONY: help install test clean

help:
>echo "SA-LSTM-AE Development Commands"
>echo "make install  Install dependencies"
>echo "make test     Run import smoke tests"
>echo "make clean    Remove build artifacts"

install:
>pip install -r requirements.txt

test:
>python -c "import config; print(config.SEED)"
>python -c "from src.models.sa_lstm_ae import SA_LSTM_AE; from src.models.lstm_ae_baseline import LSTM_AE_Baseline; from src.models.classical_baselines import ClassicalBaselines; print('All model imports OK')"
>python -c "from src.evaluation.metrics import compute_metrics, wilcoxon_test; from src.evaluation.comparison import build_comparison_table; print('All evaluation imports OK')"
>python -c "from src.data.mt5_collector import MT5Collector; from src.data.sentiment_pipeline import SentimentCollector, FinBERTLabeller; print('All data imports OK')"

clean:
>find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
>find . -name "*.pyc" -delete
>find . -type d -name .ipynb_checkpoints -exec rm -rf {} + 2>/dev/null || true
>rm -rf build/ dist/ *.egg-info/
