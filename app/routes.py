import logging
from fastapi import APIRouter, HTTPException, Request
from .schemas import PredictionInput, PredictionOutput, HealthResponse, StatusResponse
from .prediction import PredictionEngine
from .utils import utc_now_iso

logger = logging.getLogger(__name__)
router = APIRouter()

engine = PredictionEngine()


@router.get("/", response_model=StatusResponse)
async def root():
    return StatusResponse(
        service="Stock Price Predictor",
        version="1.0.0",
        status="operational"
    )


@router.get("/health", response_model=HealthResponse)
async def health():
    return HealthResponse(
        status="healthy" if engine.is_ready() else "degraded",
        model_loaded=engine.is_ready(),
        model_type="Ensemble (LSTM + LogisticRegression + SVC)",
        version="1.0.0"
    )


@router.post("/predict", response_model=PredictionOutput)
async def predict(input_data: PredictionInput, request: Request):
    logger.info("Prediction request received from %s", request.client.host)

    if not engine.is_ready():
        raise HTTPException(status_code=503, detail="Model not loaded")

    try:
        result = engine.predict(input_data.model_dump())
        logger.info(
            "Prediction result: direction=%s, confidence=%.4f, price=%.2f",
            result["direction"], result["confidence"], result["predicted_price"]
        )

        return PredictionOutput(
            predicted_price=result["predicted_price"],
            direction=result["direction"],
            confidence=result["confidence"],
            lstm_predicted_close=result["lstm_predicted_close"],
            model="Ensemble (LSTM + LR + SVC)",
            timestamp=utc_now_iso(),
            status="success",
            ensemble_components=result["ensemble_components"]
        )
    except ValueError as e:
        logger.error("Validation error: %s", e)
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:
        logger.exception("Prediction failed: %s", e)
        raise HTTPException(status_code=500, detail="Internal server error")
