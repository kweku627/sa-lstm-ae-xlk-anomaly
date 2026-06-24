"""Sentiment Data Collection and FinBERT Labelling Pipeline."""

from __future__ import annotations

import json
import os
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

import config
from .indicators import build_sentiment_indicators


np.random.seed(config.SEED)


class FinBERTLabeller:
    """Applies FinBERT sentiment scoring when the dependency is available."""

    def __init__(self):
        self.model = None
        self.tokenizer = None
        self._loaded = False

    def load(self):
        try:
            from transformers import AutoModelForSequenceClassification, AutoTokenizer  # type: ignore

            model_name = "ProsusAI/finbert"
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
            self.model.eval()
            self._loaded = True
        except ImportError:
            self._loaded = False

    def label(self, texts: list) -> list:
        if not self._loaded:
            self.load()
        if not self._loaded:
            return [0 for _ in texts]

        import torch  # type: ignore

        label_map = {"positive": 1, "neutral": 0, "negative": -1}
        scores = []
        for text in texts:
            if not text or len(str(text).strip()) < 5:
                scores.append(0)
                continue
            inputs = self.tokenizer(
                str(text),
                return_tensors="pt",
                truncation=True,
                max_length=512,
                padding=True,
            )
            with torch.no_grad():
                outputs = self.model(**inputs)
                pred_idx = int(torch.argmax(outputs.logits, dim=-1).item())
                pred_label = self.model.config.id2label[pred_idx].lower()
                scores.append(label_map.get(pred_label, 0))
        return scores


class SentimentCollector:
    """Collects social sentiment and labels it with FinBERT."""

    XLK_QUERY = "XLK OR 'xlk etf' OR 'technology select sector' OR 'tech stocks etf' lang:en -is:retweet"

    def __init__(self, bearer_token: str = None, output_dir: str = None):
        self.bearer_token = bearer_token or os.getenv("X_BEARER_TOKEN") or os.getenv("TWITTER_BEARER_TOKEN")
        self.output_dir = Path(output_dir or config.SENTIMENT_DATA_PATH)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.labeller = FinBERTLabeller()

    def fetch_recent_tweets(self, days: int = 7) -> pd.DataFrame:
        try:
            import tweepy  # type: ignore
        except ImportError:
            return pd.DataFrame()
        if not self.bearer_token:
            return pd.DataFrame()

        client = tweepy.Client(bearer_token=self.bearer_token, wait_on_rate_limit=True)
        start_time = datetime.utcnow() - timedelta(days=days)
        posts = []
        try:
            paginator = tweepy.Paginator(
                client.search_recent_tweets,
                query=self.XLK_QUERY,
                start_time=start_time,
                tweet_fields=["created_at", "text"],
                max_results=100,
            )
            for response in paginator:
                if response.data:
                    for tweet in response.data:
                        posts.append(
                            {
                                "post_text": tweet.text,
                                "timestamp": tweet.created_at.isoformat(),
                                "source": "twitter",
                                "message_id": str(tweet.id),
                            }
                        )
        except Exception:
            pass
        return pd.DataFrame(posts)

    def fetch_historical_tweets(
        self,
        start_date: str = "2022-01-01",
        end_date: str = "2024-12-31",
    ) -> pd.DataFrame:
        try:
            import tweepy  # type: ignore
        except ImportError:
            return pd.DataFrame()
        if not self.bearer_token:
            return pd.DataFrame()

        client = tweepy.Client(bearer_token=self.bearer_token, wait_on_rate_limit=True)
        posts = []
        resume_token = None
        while True:
            try:
                response = client.search_all_tweets(
                    query=self.XLK_QUERY,
                    start_time=datetime.strptime(start_date, "%Y-%m-%d"),
                    end_time=datetime.strptime(end_date, "%Y-%m-%d"),
                    tweet_fields=["created_at", "text"],
                    max_results=500,
                    next_token=resume_token,
                )
                if response.data:
                    for tweet in response.data:
                        posts.append(
                            {
                                "post_text": tweet.text,
                                "timestamp": tweet.created_at.isoformat(),
                                "source": "twitter",
                                "message_id": str(tweet.id),
                            }
                        )
                resume_token = getattr(response, "meta", {}).get("next_token")
                self._save_checkpoint(posts, resume_token)
                if not resume_token:
                    break
            except Exception:
                self._save_checkpoint(posts, resume_token)
                break
        return pd.DataFrame(posts)

    def _save_checkpoint(self, posts: list, resume_token: str):
        checkpoint = {
            "posts_collected": len(posts),
            "resume_token": resume_token,
            "timestamp": datetime.utcnow().isoformat(),
        }
        checkpoint_path = self.output_dir / "scraper_checkpoint.json"
        with open(checkpoint_path, "w", encoding="utf-8") as f:
            json.dump(checkpoint, f)

    def label_sentiment(self, df: pd.DataFrame) -> pd.DataFrame:
        if df.empty:
            return df
        df = df.copy()
        df["sentiment_score"] = self.labeller.label(df["post_text"].tolist())
        df["sentiment_label"] = df["sentiment_score"].map({1: "bullish", 0: "neutral", -1: "bearish"})
        return df

    def aggregate_to_4h(self, df: pd.DataFrame) -> pd.DataFrame:
        if df.empty:
            return pd.DataFrame(columns=["timestamp", "sentiment_score", "sentiment_source_count"])
        df = df.copy()
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        df = df.set_index("timestamp")
        df_agg = df["sentiment_score"].resample("4H").agg(["mean", "count"]).reset_index()
        df_agg = df_agg.rename(
            columns={"mean": "sentiment_score", "count": "sentiment_source_count"}
        )
        df_agg["sentiment_score"] = df_agg["sentiment_score"].fillna(0)
        return build_sentiment_indicators(df_agg)

    def save(self, df: pd.DataFrame, filename: str = "xlk_sentiment_labeled.csv"):
        path = self.output_dir / filename
        df.to_csv(path, index=False)
