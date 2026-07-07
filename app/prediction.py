import os
import logging
import numpy as np
import pandas as pd
import joblib
from tensorflow.keras.models import load_model
from scipy.stats import mode
from .utils import (
    MODEL_DIR, get_feature_names, get_selected_features,
    get_lstm_features, load_json_artifact
)

logger = logging.getLogger(__name__)

N_LAGS = 20


class PredictionEngine:
    def __init__(self):
        self.models = {}
        self.scalers = {}
        self.selected_features = get_selected_features()
        self.lstm_features = get_lstm_features()
        self.feature_names = get_feature_names()
        self.final_features = None
        self.load_models()

    def load_models(self):
        try:
            self.models["logistic"] = joblib.load(
                os.path.join(MODEL_DIR, "logistic_refiner.pkl")
            )
            self.models["svc"] = joblib.load(
                os.path.join(MODEL_DIR, "svc_refiner.pkl")
            )
            self.models["lstm"] = load_model(
                os.path.join(MODEL_DIR, "lstm_forecaster.h5")
            )
            self.scalers["classifier"] = joblib.load(
                os.path.join(MODEL_DIR, "classifier_scaler.pkl")
            )
            self.scalers["lstm"] = joblib.load(
                os.path.join(MODEL_DIR, "lstm_scaler.pkl")
            )
            self.scalers["lstm_feature"] = joblib.load(
                os.path.join(MODEL_DIR, "lstm_feature_scaler.pkl")
            )

            final_path = os.path.join(MODEL_DIR, "final_features.json")
            if os.path.exists(final_path):
                try:
                    self.final_features = load_json_artifact("final_features.json")
                except Exception:
                    logger.warning("Could not parse final_features.json, using defaults")
                    self.final_features = None
            else:
                self.final_features = None

            if self.final_features is None:
                self.final_features = self.selected_features + ["lstm_pred_close_scaled"]

            logger.info("All models and scalers loaded successfully")
            self._log_model_shapes()
            return True
        except Exception as e:
            logger.error("Failed to load models: %s", e)
            return False

    def _log_model_shapes(self):
        try:
            logger.info("LogisticRegression features: %d",
                        self.models["logistic"].coef_.shape[1])
            logger.info("SVC expected features: %d (from support vectors)",
                        self.models["svc"].support_vectors_.shape[1])
            logger.info("LSTM input shape: %s",
                        self.models["lstm"].input_shape)
        except Exception as e:
            logger.warning("Could not log model shapes: %s", e)

    def is_ready(self):
        return all(k in self.models for k in ("logistic", "svc", "lstm"))

    def predict(self, input_data: dict) -> dict:
        if not self.is_ready():
            raise RuntimeError("Models not loaded")

        df = self._prepare_dataframe(input_data)

        X_scaled = self.scalers["classifier"].transform(df[self.feature_names])

        lstm_df = df[self.lstm_features].copy()
        lstm_scaled = self.scalers["lstm"].transform(lstm_df)

        X_seq = self._build_sequence(lstm_scaled)

        lstm_pred_scaled = self.models["lstm"].predict(X_seq, verbose=0).flatten()

        dummy = np.zeros((len(lstm_pred_scaled), lstm_scaled.shape[1]))
        dummy[:, 0] = lstm_pred_scaled
        inv = self.scalers["lstm"].inverse_transform(dummy)
        lstm_pred_close = float(inv[0, 0])

        lstm_pred_close_scaled = self.scalers["lstm_feature"].transform(
            lstm_pred_scaled.reshape(-1, 1)
        ).flatten()

        cls_features = pd.DataFrame(
            X_scaled,
            columns=self.feature_names
        )

        extra_count = cls_features.shape[1] - len(self.selected_features)
        col_names = self.selected_features + [
            f"extra_{i}" for i in range(extra_count)
        ]
        X_cls = pd.DataFrame(X_scaled, columns=col_names)

        X_cls["lstm_pred_close_scaled"] = lstm_pred_close_scaled

        y_pred_lr = self.models["logistic"].predict(
            X_cls[self.final_features]
        )
        y_pred_svc = self.models["svc"].predict(X_cls)

        ensemble = mode(np.vstack([y_pred_lr, y_pred_svc]), axis=0)
        ensemble_pred = int(ensemble.mode.flatten()[0])

        if hasattr(self.models["svc"], "predict_proba"):
            svc_proba = self.models["svc"].predict_proba(X_cls)
            confidence = float(np.max(svc_proba[0]))
        else:
            confidence = 0.5 + 0.5 * abs(float(y_pred_lr[0]) - 0.5)

        direction = "UP" if ensemble_pred == 1 else "DOWN"

        return {
            "predicted_price": lstm_pred_close,
            "direction": direction,
            "confidence": round(confidence, 4),
            "lstm_predicted_close": round(lstm_pred_close, 4),
            "ensemble_components": {
                "logistic_regression": int(y_pred_lr[0]),
                "svc": int(y_pred_svc[0]),
                "ensemble_vote": ensemble_pred
            }
        }

    def _prepare_dataframe(self, input_data: dict) -> pd.DataFrame:
        df = pd.DataFrame([input_data])
        if "Date" not in df.columns:
            df["Date"] = "2000-01-01"
        df.sort_values("Date", inplace=True, ignore_index=True)
        return df

    def _build_sequence(self, scaled_array: np.ndarray) -> np.ndarray:
        if len(scaled_array) < N_LAGS:
            repeats = N_LAGS - len(scaled_array)
            last_row = scaled_array[-1:] if len(scaled_array) > 0 else scaled_array
            pad = np.repeat(last_row if len(scaled_array) > 0 else scaled_array, repeats, axis=0)
            seq_array = np.vstack([pad, scaled_array]) if len(scaled_array) > 0 else pad
        elif len(scaled_array) == N_LAGS:
            seq_array = scaled_array
        else:
            seq_array = scaled_array[-N_LAGS:]

        return seq_array[np.newaxis, :, :]

    def get_model_info(self) -> dict:
        return {
            "model_type": "Ensemble (LSTM + LogisticRegression + SVC)",
            "lstm_lookback_days": N_LAGS,
            "selected_features": self.selected_features,
            "total_features": len(self.feature_names),
            "classifier_final_features": len(self.final_features) if self.final_features else 11
        }
