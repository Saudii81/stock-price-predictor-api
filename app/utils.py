import os
import json
import logging
from datetime import datetime, timezone
from pathlib import Path

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = os.path.join(BASE_DIR, "model")


def load_json_artifact(name: str):
    path = os.path.join(MODEL_DIR, name)
    with open(path, "r") as f:
        return json.load(f)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def get_feature_names() -> list:
    return [
        "sentiment", "sentiment_pos", "sentiment_neu", "sentiment_neg",
        "Open", "High", "Low", "Close", "Volume",
        "SMA_5", "SMA_10", "EMA_5", "EMA_10",
        "MACD", "RSI", "OBV"
    ]


def get_selected_features() -> list:
    return [
        "RSI", "SMA_5", "MACD", "Close", "Volume",
        "SMA_10", "High", "sentiment_neu", "Low", "OBV"
    ]


def get_lstm_features() -> list:
    return ["Close"] + get_selected_features()
