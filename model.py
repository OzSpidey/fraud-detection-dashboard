"""model.py - Ensemble fraud detection model: XGBoost + Isolation Forest + SHAP."""
from __future__ import annotations
import logging, os, pickle
from typing import Any
import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    accuracy_score, auc, f1_score, precision_recall_curve,
    precision_score, recall_score, roc_auc_score, roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier
import config

logger = logging.getLogger(__name__)


def _build_feature_names() -> list[str]:
    """Return ordered feature names matching model input columns."""
    return ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]


def _scale_features(
    df: pd.DataFrame, scaler: StandardScaler, fit: bool = False
) -> pd.DataFrame:
    """Apply StandardScaler to Time and Amount only; V1-V28 are already PCA-scaled."""
    out = df.copy()
    cols = ["Time", "Amount"]
    if fit:
        out[cols] = scaler.fit_transform(out[cols])
    else:
        out[cols] = scaler.transform(out[cols])
    return out


def _normalize_iso_scores(
    raw: np.ndarray, iso_min: float, iso_max: float
) -> np.ndarray:
    """Normalize Isolation Forest scores to [0,1] where 1 = most anomalous."""
    if iso_max == iso_min:
        return np.zeros_like(raw, dtype=float)
    normalized = np.clip((raw - iso_min) / (iso_max - iso_min), 0.0, 1.0)
    return 1.0 - normalized


def _compute_metrics(
    y_true: np.ndarray,
    xgb_proba: np.ndarray,
    iso_normalized: np.ndarray,
) -> dict[str, Any]:
    """Compute full metric suite; find optimal threshold by max-F1 on PR curve."""
    ensemble = np.clip(
        config.ENSEMBLE_XGB_WEIGHT * xgb_proba
        + config.ENSEMBLE_ISO_WEIGHT * iso_normalized,
        0.0, 1.0,
    )
    auc_roc = float(roc_auc_score(y_true, ensemble))
    precision_arr, recall_arr, thresholds_pr = precision_recall_curve(y_true, ensemble)
    auc_pr = float(auc(recall_arr, precision_arr))
    denom = precision_arr[:-1] + recall_arr[:-1]
    f1_scores = np.where(
        denom == 0,
        0.0,
        2.0 * precision_arr[:-1] * recall_arr[:-1] / (denom + 1e-12),
    )
    best_idx = int(np.argmax(f1_scores))
    optimal_threshold = float(thresholds_pr[best_idx])
    y_pred = (ensemble >= optimal_threshold).astype(int)
    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    tn = int(((y_pred == 0) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())
    fpr_val = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    fpr_arr, tpr_arr, _ = roc_curve(y_true, ensemble)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "auc_roc": auc_roc,
        "auc_pr": auc_pr,
        "false_positive_rate": fpr_val,
        "optimal_threshold": optimal_threshold,
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "precision_curve": precision_arr.tolist(),
        "recall_curve": recall_arr.tolist(),
        "thresholds_pr": thresholds_pr.tolist(),
        "fpr_curve": fpr_arr.tolist(),
        "tpr_curve": tpr_arr.tolist(),
    }

def train_and_save(df: pd.DataFrame) -> dict[str, Any]:
    """Train ensemble, compute SHAP values, save artifacts, return metrics dict."""
    logger.info("Starting model training pipeline.")
    feature_names = _build_feature_names()
    X_df = df[feature_names].copy()
    y = df["Class"].values
    X_train, X_test, y_train, y_test = train_test_split(
        X_df, y,
        test_size=config.TEST_SIZE,
        stratify=y,
        random_state=config.RANDOM_STATE,
    )
    logger.info("Train: %d rows | Test: %d rows", len(X_train), len(X_test))
    scaler = StandardScaler()
    X_train_scaled = _scale_features(X_train, scaler, fit=True)
    X_test_scaled = _scale_features(X_test, scaler, fit=False)
    n_neg = int((y_train == 0).sum())
    n_pos = int((y_train == 1).sum())
    spw = n_neg / max(n_pos, 1)
    logger.info("XGBoost scale_pos_weight=%.2f (neg=%d, pos=%d)", spw, n_neg, n_pos)
    xgb = XGBClassifier(
        n_estimators=config.XGB_N_ESTIMATORS,
        max_depth=config.XGB_MAX_DEPTH,
        learning_rate=config.XGB_LEARNING_RATE,
        subsample=config.XGB_SUBSAMPLE,
        colsample_bytree=config.XGB_COLSAMPLE_BYTREE,
        scale_pos_weight=spw,
        use_label_encoder=False,
        eval_metric=config.XGB_EVAL_METRIC,
        random_state=config.RANDOM_STATE,
        n_jobs=-1,
    )
    logger.info("Training XGBoost (%d estimators)...", config.XGB_N_ESTIMATORS)
    xgb.fit(X_train_scaled, y_train)
    logger.info("XGBoost training complete.")
    iso = IsolationForest(
        n_estimators=config.ISO_N_ESTIMATORS,
        contamination=config.ISO_CONTAMINATION,
        random_state=config.RANDOM_STATE,
        n_jobs=-1,
    )
    logger.info("Training Isolation Forest (%d estimators)...", config.ISO_N_ESTIMATORS)
    iso.fit(X_train_scaled)
    logger.info("Isolation Forest training complete.")
    iso_raw_train = iso.score_samples(X_train_scaled)
    iso_norm_min = float(iso_raw_train.min())
    iso_norm_max = float(iso_raw_train.max())
    xgb_proba_test = xgb.predict_proba(X_test_scaled)[:, 1]
    iso_raw_test = iso.score_samples(X_test_scaled)
    iso_norm_test = _normalize_iso_scores(iso_raw_test, iso_norm_min, iso_norm_max)
    metrics = _compute_metrics(y_test, xgb_proba_test, iso_norm_test)
    logger.info(
        "Test metrics -> AUC-ROC=%.4f | AUC-PR=%.4f | F1=%.4f | threshold=%.4f",
        metrics["auc_roc"], metrics["auc_pr"], metrics["f1"],
        metrics["optimal_threshold"],
    )
    sample_size = min(config.SHAP_SAMPLE_SIZE, len(X_test_scaled))
    shap_sample = X_test_scaled.sample(n=sample_size, random_state=config.RANDOM_STATE)
    logger.info("Computing SHAP values on %d-row sample...", sample_size)
    explainer = shap.TreeExplainer(xgb)
    shap_values = explainer.shap_values(shap_sample)
    logger.info("SHAP computation complete.")
    os.makedirs(config.DATA_DIR, exist_ok=True)
    model_artifact: dict[str, Any] = {
        "xgb": xgb, "iso_forest": iso, "scaler": scaler,
        "optimal_threshold": metrics["optimal_threshold"],
        "metrics": metrics, "feature_names": feature_names,
        "iso_norm_min": iso_norm_min, "iso_norm_max": iso_norm_max,
        "X_test": X_test_scaled, "y_test": y_test,
        "xgb_proba_test": xgb_proba_test, "iso_norm_test": iso_norm_test,
    }
    with open(config.MODEL_PATH, "wb") as fh:
        pickle.dump(model_artifact, fh, protocol=pickle.HIGHEST_PROTOCOL)
    logger.info("Model artifact saved to %s", config.MODEL_PATH)
    shap_artifact: dict[str, Any] = {
        "shap_values": shap_values, "X_sample": shap_sample,
        "feature_names": feature_names,
    }
    with open(config.SHAP_PATH, "wb") as fh:
        pickle.dump(shap_artifact, fh, protocol=pickle.HIGHEST_PROTOCOL)
    logger.info("SHAP artifact saved to %s", config.SHAP_PATH)
    return metrics


def load_artifacts() -> dict[str, Any]:
    """Load model.pkl and shap_data.pkl, return combined artifacts dict."""
    with open(config.MODEL_PATH, "rb") as fh:
        model_data: dict[str, Any] = pickle.load(fh)
    with open(config.SHAP_PATH, "rb") as fh:
        shap_data: dict[str, Any] = pickle.load(fh)
    combined = {**model_data, **shap_data}
    logger.info("Artifacts loaded: model + SHAP.")
    return combined


def predict_batch(artifacts: dict[str, Any], X: pd.DataFrame) -> np.ndarray:
    """Return ensemble fraud scores in [0,1] for a batch of transactions."""
    X_scaled = _scale_features(X, artifacts["scaler"], fit=False)
    xgb_proba = artifacts["xgb"].predict_proba(X_scaled)[:, 1]
    iso_raw = artifacts["iso_forest"].score_samples(X_scaled)
    iso_norm = _normalize_iso_scores(
        iso_raw, artifacts["iso_norm_min"], artifacts["iso_norm_max"])
    return np.clip(
        config.ENSEMBLE_XGB_WEIGHT * xgb_proba + config.ENSEMBLE_ISO_WEIGHT * iso_norm,
        0.0, 1.0,
    )


def predict_single(artifacts: dict[str, Any], row: pd.Series) -> tuple[float, np.ndarray]:
    """Return (ensemble_fraud_score, shap_values_array) for a single transaction."""
    feature_names: list[str] = artifacts["feature_names"]
    X = pd.DataFrame([row[feature_names].values], columns=feature_names)
    fraud_score = float(predict_batch(artifacts, X)[0])
    X_scaled = _scale_features(X, artifacts["scaler"], fit=False)
    explainer = shap.TreeExplainer(artifacts["xgb"])
    shap_vals = explainer.shap_values(X_scaled)
    return fraud_score, np.array(shap_vals[0])


def get_metrics(artifacts: dict[str, Any]) -> dict[str, Any]:
    """Return the stored metrics dict from the loaded artifacts."""
    return artifacts["metrics"]
