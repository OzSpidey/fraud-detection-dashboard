"""simulator.py - Live stream simulation engine for the fraud dashboard."""
from __future__ import annotations
import logging
from typing import Any
import numpy as np
import pandas as pd
import config
import model as mdl

logger = logging.getLogger(__name__)


def init_stream_state() -> dict[str, Any]:
    """Return the initial stream state dict for dcc.Store."""
    return {
        "index": 0,
        "buffer": [],
        "running": False,
        "speed": config.SPEED_OPTIONS[0],
        "tp": 0, "fp": 0, "tn": 0, "fn": 0,
        "fraud_history": [],
        "fpr_history": [],
    }


def _safe_divide(numerator: float, denominator: float, default: float = 0.0) -> float:
    """Divide numerator by denominator; return default if denominator is zero."""
    return numerator / denominator if denominator != 0 else default


def advance_stream(
    state: dict[str, Any],
    artifacts: dict[str, Any],
    X_test: pd.DataFrame,
    y_test: pd.Series,
    n: int,
) -> dict[str, Any]:
    """Advance stream by n transactions, update state, return updated state."""
    idx: int = state["index"]
    total_rows = len(X_test)
    if idx >= total_rows:
        logger.info("Stream reached end of test set. Wrapping.")
        idx = 0
        state = init_stream_state()

    end_idx = min(idx + n, total_rows)
    batch = X_test.iloc[idx:end_idx]
    labels = y_test.iloc[idx:end_idx].values
    threshold: float = artifacts["optimal_threshold"]

    # X_test is already scaled at module level
    X_scaled = batch  # already StandardScaler-transformed
    xgb_probas = artifacts["xgb"].predict_proba(X_scaled)[:, 1]
    iso_raw = artifacts["iso_forest"].score_samples(X_scaled)
    iso_norm = mdl._normalize_iso_scores(
        iso_raw, artifacts["iso_norm_min"], artifacts["iso_norm_max"])
    scores = np.clip(
        config.ENSEMBLE_XGB_WEIGHT * xgb_probas + config.ENSEMBLE_ISO_WEIGHT * iso_norm,
        0.0, 1.0,
    )

    new_rows: list[dict[str, Any]] = []
    tp, fp, tn, fn = state["tp"], state["fp"], state["tn"], state["fn"]

    for i, (score, actual) in enumerate(zip(scores.tolist(), labels.tolist())):
        predicted = 1 if score >= threshold else 0
        if predicted == 1 and actual == 1:
            tp += 1
        elif predicted == 1 and actual == 0:
            fp += 1
        elif predicted == 0 and actual == 1:
            fn += 1
        else:
            tn += 1
        global_idx = idx + i
        row_dict = format_transaction_row(
            global_idx, batch.iloc[i], float(score),
            float(xgb_probas[i]), float(iso_norm[i]),
            int(actual), threshold,
        )
        new_rows.append(row_dict)

    buffer: list[dict[str, Any]] = state["buffer"] + new_rows
    buffer = buffer[-config.STREAM_BUFFER_SIZE:]

    # Running fraud rate for this tick
    tick_fraud_rate = sum(1 for r in new_rows if r["predicted"] == 1) / max(len(new_rows), 1)
    fpr_running = _safe_divide(fp, fp + tn)

    fraud_history: list[float] = state["fraud_history"] + [tick_fraud_rate]
    fraud_history = fraud_history[-config.STREAM_HISTORY_LEN:]
    fpr_history: list[float] = state["fpr_history"] + [fpr_running]
    fpr_history = fpr_history[-config.STREAM_HISTORY_LEN:]

    state["index"] = end_idx
    state["buffer"] = buffer
    state["tp"] = tp
    state["fp"] = fp
    state["tn"] = tn
    state["fn"] = fn
    state["fraud_history"] = fraud_history
    state["fpr_history"] = fpr_history
    return state


def format_transaction_row(
    idx: int,
    row: pd.Series,
    score: float,
    xgb_score: float,
    iso_score: float,
    actual: int,
    threshold: float,
) -> dict[str, Any]:
    """Format a transaction for display in the live table."""
    predicted = 1 if score >= threshold else 0
    correct = predicted == actual
    return {
        "idx": idx,
        "time": float(row["Time"]),
        "amount": float(row["Amount"]),
        "score": score,
        "xgb_score": xgb_score,
        "iso_score": iso_score,
        "predicted": predicted,
        "actual": actual,
        "correct": correct,
    }
