from pydantic import BaseModel, Field
from typing import Optional


class PredictionInput(BaseModel):
    sentiment: float = Field(..., description="Overall sentiment score")
    sentiment_pos: float = Field(..., description="Positive sentiment score")
    sentiment_neu: float = Field(..., description="Neutral sentiment score")
    sentiment_neg: float = Field(..., description="Negative sentiment score")
    Open: float = Field(..., description="Opening price")
    High: float = Field(..., description="Highest price of the day")
    Low: float = Field(..., description="Lowest price of the day")
    Close: float = Field(..., description="Closing price")
    Volume: float = Field(..., description="Trading volume")
    SMA_5: float = Field(..., description="5-day Simple Moving Average")
    SMA_10: float = Field(..., description="10-day Simple Moving Average")
    EMA_5: float = Field(..., description="5-day Exponential Moving Average")
    EMA_10: float = Field(..., description="10-day Exponential Moving Average")
    MACD: float = Field(..., description="Moving Average Convergence Divergence")
    RSI: float = Field(..., description="Relative Strength Index")
    OBV: float = Field(..., description="On-Balance Volume")

    class Config:
        json_schema_extra = {
            "example": {
                "sentiment": -0.8627,
                "sentiment_pos": 0.102,
                "sentiment_neu": 0.746,
                "sentiment_neg": 0.152,
                "Open": 3953.22,
                "High": 4028.57,
                "Low": 3929.37,
                "Close": 4018.88,
                "Volume": 21200.0,
                "SMA_5": 4099.686,
                "SMA_10": 4078.185,
                "EMA_5": 4073.475,
                "EMA_10": 4095.930,
                "MACD": -38.274,
                "RSI": 28.271,
                "OBV": -84180800.0
            }
        }


class PredictionOutput(BaseModel):
    predicted_price: float
    direction: str
    confidence: float
    lstm_predicted_close: float
    model: str
    timestamp: str
    status: str
    ensemble_components: dict


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_type: str
    version: str


class StatusResponse(BaseModel):
    service: str
    version: str
    status: str
