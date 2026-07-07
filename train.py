"""
Model training script for Stock Price Prediction Ensemble.

Reproduces the notebook Ensemble_stock_price_model.ipynb and saves
all model artifacts required by the prediction API.
"""

import os
import warnings
import json
import numpy as np
import pandas as pd
from scipy.stats import mode
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
import xgboost as xgb
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
import joblib

warnings.filterwarnings('ignore')

SEED = 42
N_LAGS = 20
TEST_SIZE = 0.2
DATA_PATH = "refined_merged_data.csv"
MODEL_DIR = "model"

np.random.seed(SEED)
tf.random.set_seed(SEED)

# ---------------------------------------------------------------------------
# 1. Load & prepare data
# ---------------------------------------------------------------------------
df = pd.read_csv(DATA_PATH)
df.sort_values('Date', inplace=True, ignore_index=True)

features = [c for c in df.columns if c not in ['Date', 'Close_next', 'Target']]
features = [c for c in features if pd.api.types.is_numeric_dtype(df[c])]

df['Close_next'] = df['Close'].shift(-1)
df.dropna(subset=['Close_next'], inplace=True)
df['Target'] = (df['Close_next'] > df['Close']).astype(int)

X = df[features].copy()
y = df['Target'].copy()

# ---------------------------------------------------------------------------
# 2. Feature scaling (classifier scaler)
# ---------------------------------------------------------------------------
scaler = StandardScaler()
X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=X.columns, index=X.index)

# ---------------------------------------------------------------------------
# 3. Feature importance via RF + XGB
# ---------------------------------------------------------------------------
rf = RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=-1)
rf.fit(X, y)
rf_importances = pd.Series(rf.feature_importances_, index=X.columns)

xgb_clf = xgb.XGBClassifier(
    n_estimators=200, use_label_encoder=False,
    eval_metric='logloss', random_state=SEED
)
xgb_clf.fit(scaler.fit_transform(X), y)
xgb_importances = pd.Series(xgb_clf.feature_importances_, index=X.columns)

feat_scores = (rf_importances.rank(ascending=False) + xgb_importances.rank(ascending=False)) / 2.0
selected_features = feat_scores.sort_values().index[:10].tolist()

print("Selected features:", selected_features)
with open(f"{MODEL_DIR}/selected_features.json", "w") as f:
    json.dump(selected_features, f)

# ---------------------------------------------------------------------------
# 4. LSTM data preparation
# ---------------------------------------------------------------------------
lstm_features = ['Close'] + selected_features
lstm_df = df[lstm_features].copy()

lstm_scaler = StandardScaler()
lstm_scaled = lstm_scaler.fit_transform(lstm_df)


def build_sequences(array, n_lags):
    X_seq, y_seq = [], []
    for i in range(n_lags, len(array)):
        X_seq.append(array[i - n_lags:i, :])
        y_seq.append(array[i, 0])
    return np.array(X_seq), np.array(y_seq)


X_seq, y_seq = build_sequences(lstm_scaled, N_LAGS)

seq_start_idx = N_LAGS
X_scaled_seq = X_scaled.iloc[seq_start_idx:].values
y_seq_class = y.iloc[seq_start_idx:].reset_index(drop=True).to_numpy()

n = X_scaled_seq.shape[0]
split_idx = int(n * (1 - TEST_SIZE))

X_train_seq, X_test_seq = X_seq[:split_idx], X_seq[split_idx:]
y_train_seq, y_test_seq = y_seq[:split_idx], y_seq[split_idx:]

X_train_cls = X_scaled_seq[:split_idx].copy()
X_test_cls = X_scaled_seq[split_idx:].copy()
y_train_cls = y_seq_class[:split_idx].copy()
y_test_cls = y_seq_class[split_idx:].copy()

# ---------------------------------------------------------------------------
# 5. Train LSTM regressor
# ---------------------------------------------------------------------------
n_features = X_train_seq.shape[2]
model = Sequential([
    LSTM(64, input_shape=(N_LAGS, n_features), return_sequences=True),
    Dropout(0.2),
    LSTM(32, return_sequences=False),
    Dropout(0.2),
    Dense(16, activation='relu'),
    Dense(1)
])
model.compile(optimizer='adam', loss='mse')

es = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True, verbose=1)
model.fit(
    X_train_seq, y_train_seq,
    validation_data=(X_test_seq, y_test_seq),
    epochs=100, batch_size=32, callbacks=[es], verbose=1
)

# ---------------------------------------------------------------------------
# 6. LSTM predictions as classifier features
# ---------------------------------------------------------------------------
lstm_train_preds = model.predict(X_train_seq).flatten()
lstm_test_preds = model.predict(X_test_seq).flatten()

col_names = selected_features + [f"extra_{i}" for i in range(X_train_cls.shape[1] - len(selected_features))]
X_train_cls = pd.DataFrame(X_train_cls, columns=col_names)
X_test_cls = pd.DataFrame(X_test_cls, columns=col_names)

X_train_cls['lstm_pred_close'] = lstm_train_preds
X_test_cls['lstm_pred_close'] = lstm_test_preds

lstm_feature_scaler = StandardScaler()
X_train_cls['lstm_pred_close_scaled'] = lstm_feature_scaler.fit_transform(
    X_train_cls[['lstm_pred_close']]
)
X_test_cls['lstm_pred_close_scaled'] = lstm_feature_scaler.transform(
    X_test_cls[['lstm_pred_close']]
)

X_train_cls.drop(columns=['lstm_pred_close'], inplace=True)
X_test_cls.drop(columns=['lstm_pred_close'], inplace=True)

final_features = [f for f in selected_features if f in X_train_cls.columns]
final_features.append('lstm_pred_close_scaled')
print("Final features:", final_features)

# ---------------------------------------------------------------------------
# 7. Train classifiers
# ---------------------------------------------------------------------------
logreg = LogisticRegression(max_iter=1000, random_state=SEED)
svc = SVC(probability=True, kernel='rbf', C=1.0, random_state=SEED)

logreg.fit(X_train_cls[final_features], y_train_cls)
svc.fit(X_train_cls, y_train_cls)

# ---------------------------------------------------------------------------
# 8. Evaluate
# ---------------------------------------------------------------------------
y_pred_lr = logreg.predict(X_test_cls[final_features])
y_pred_svc = svc.predict(X_test_cls)
ensemble_preds = mode(np.vstack([y_pred_lr, y_pred_svc]), axis=0).mode.flatten()

print(f"LR Accuracy:      {accuracy_score(y_test_cls, y_pred_lr):.4f}")
print(f"SVC Accuracy:     {accuracy_score(y_test_cls, y_pred_svc):.4f}")
print(f"Ensemble Accuracy:{accuracy_score(y_test_cls, ensemble_preds):.4f}")

# ---------------------------------------------------------------------------
# 9. Save all artifacts
# ---------------------------------------------------------------------------
os.makedirs(MODEL_DIR, exist_ok=True)

joblib.dump(logreg, f"{MODEL_DIR}/logistic_refiner.pkl")
joblib.dump(svc, f"{MODEL_DIR}/svc_refiner.pkl")
model.save(f"{MODEL_DIR}/lstm_forecaster.h5")
joblib.dump(scaler, f"{MODEL_DIR}/classifier_scaler.pkl")
joblib.dump(lstm_scaler, f"{MODEL_DIR}/lstm_scaler.pkl")
joblib.dump(lstm_feature_scaler, f"{MODEL_DIR}/lstm_feature_scaler.pkl")
with open(f"{MODEL_DIR}/final_features.json", "w") as f:
    json.dump(final_features, f)

print("All model artifacts saved to", MODEL_DIR)
print("Done.")
