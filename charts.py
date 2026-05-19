"""charts.py - All Plotly figure-building functions for the fraud dashboard."""
from __future__ import annotations
import logging
from typing import Any
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import config

logger = logging.getLogger(__name__)
PL = config.BASE_LAYOUT


def _empty_figure(title: str = "") -> go.Figure:
    """Return a blank styled figure with optional title."""
    layout = {**PL, "title": {"text": title, "font": {"color": config.TEXT}}}
    return go.Figure(layout=layout)


def build_stream_fraud_chart(fraud_history: list[float]) -> go.Figure:
    """Build running fraud detection rate line chart."""
    x = list(range(len(fraud_history)))
    layout = {**PL,
        "title": {"text": "Fraud Detection Rate", "font": {"color": config.TEXT, "size": 13}},
        "yaxis": {**PL["yaxis"], "tickformat": ".0%", "range": [0, 1]},
    }
    fig = go.Figure(layout=layout)
    fig.add_trace(go.Scatter(
        x=x, y=fraud_history, mode="lines",
        line=dict(color=config.RED, width=2),
        fill="tozeroy", fillcolor="rgba(239,68,68,0.10)", name="Fraud Rate",
    ))
    return fig


def build_stream_fpr_chart(fpr_history: list[float]) -> go.Figure:
    """Build running false positive rate line chart."""
    x = list(range(len(fpr_history)))
    y_max = max(max(fpr_history, default=0.01) * 2, 0.01)
    layout = {**PL,
        "title": {"text": "False Positive Rate", "font": {"color": config.TEXT, "size": 13}},
        "yaxis": {**PL["yaxis"], "tickformat": ".3%", "range": [0, y_max]},
    }
    fig = go.Figure(layout=layout)
    fig.add_trace(go.Scatter(
        x=x, y=fpr_history, mode="lines",
        line=dict(color=config.ORANGE, width=2),
        fill="tozeroy", fillcolor="rgba(249,115,22,0.10)", name="FPR",
    ))
    return fig


def build_roc_curve(metrics: dict) -> go.Figure:
    """Build ROC curve with diagonal baseline."""
    fpr = metrics.get("fpr_curve", [0, 1])
    tpr = metrics.get("tpr_curve", [0, 1])
    auc_roc = metrics.get("auc_roc", 0.0)
    layout = {**PL,
        "title": {"text": f"ROC Curve  (AUC = {auc_roc:.4f})", "font": {"color": config.TEXT}},
        "xaxis": {**PL["xaxis"], "title": {"text": "False Positive Rate", "font": {"color": config.MUTED}}, "range": [0, 1]},
        "yaxis": {**PL["yaxis"], "title": {"text": "True Positive Rate", "font": {"color": config.MUTED}}, "range": [0, 1]},
    }
    fig = go.Figure(layout=layout)
    fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines",
        line=dict(color=config.ACCENT, width=2), name=f"AUC={auc_roc:.4f}"))
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines",
        line=dict(color=config.MUTED, width=1, dash="dash"), name="Random"))
    return fig


def build_pr_curve(metrics: dict) -> go.Figure:
    """Build Precision-Recall curve with baseline."""
    precision = metrics.get("precision_curve", [1, 0])
    recall = metrics.get("recall_curve", [0, 1])
    auc_pr = metrics.get("auc_pr", 0.0)
    tp = metrics.get("tp", 0)
    fn = metrics.get("fn", 1)
    fraud_rate = tp / max(tp + fn, 1)
    layout = {**PL,
        "title": {"text": f"Precision-Recall  (AUC = {auc_pr:.4f})", "font": {"color": config.TEXT}},
        "xaxis": {**PL["xaxis"], "title": {"text": "Recall", "font": {"color": config.MUTED}}, "range": [0, 1]},
        "yaxis": {**PL["yaxis"], "title": {"text": "Precision", "font": {"color": config.MUTED}}, "range": [0, 1]},
    }
    fig = go.Figure(layout=layout)
    fig.add_trace(go.Scatter(x=recall, y=precision, mode="lines",
        line=dict(color=config.BLUE, width=2), name=f"AUC-PR={auc_pr:.4f}"))
    fig.add_trace(go.Scatter(x=[0, 1], y=[fraud_rate, fraud_rate], mode="lines",
        line=dict(color=config.MUTED, width=1, dash="dash"), name="Baseline"))
    return fig


def build_confusion_matrix(metrics: dict) -> go.Figure:
    """Build annotated confusion matrix heatmap."""
    tp = metrics.get("tp", 0)
    fp = metrics.get("fp", 0)
    tn = metrics.get("tn", 0)
    fn = metrics.get("fn", 0)
    z = [[tn, fp], [fn, tp]]
    nl = chr(10)
    text_vals = [
        ["TN" + nl + "{:,}".format(tn), "FP" + nl + "{:,}".format(fp)],
        ["FN" + nl + "{:,}".format(fn), "TP" + nl + "{:,}".format(tp)],
    ]
    layout = {**PL,
        "title": {"text": "Confusion Matrix", "font": {"color": config.TEXT}},
        "xaxis": {**PL["xaxis"], "tickvals": [0, 1], "ticktext": ["Pred Legit", "Pred Fraud"]},
        "yaxis": {**PL["yaxis"], "tickvals": [0, 1], "ticktext": ["Actual Legit", "Actual Fraud"]},
    }
    fig = go.Figure(layout=layout)
    fig.add_trace(go.Heatmap(
        z=z, text=text_vals, texttemplate="%{text}",
        colorscale=[[0.0, "rgba(30,30,60,1)"], [0.5, "rgba(124,58,237,0.6)"], [1.0, "rgba(124,58,237,1)"]],
        showscale=False, textfont={"color": config.TEXT, "size": 14},
    ))
    return fig


def build_threshold_sensitivity(artifacts: dict) -> go.Figure:
    """Build threshold sensitivity chart: precision/recall/f1 vs threshold."""
    from sklearn.metrics import precision_score, recall_score, f1_score
    ensemble = np.clip(
        config.ENSEMBLE_XGB_WEIGHT * artifacts["xgb_proba_test"]
        + config.ENSEMBLE_ISO_WEIGHT * artifacts["iso_norm_test"],
        0.0, 1.0,
    )
    y_true = artifacts["y_test"]
    thresholds = np.arange(
        config.THRESHOLD_RANGE_START,
        config.THRESHOLD_RANGE_STOP,
        config.THRESHOLD_RANGE_STEP,
    )
    prec_vals, rec_vals, f1_vals = [], [], []
    for t in thresholds:
        y_pred = (ensemble >= t).astype(int)
        prec_vals.append(float(precision_score(y_true, y_pred, zero_division=0)))
        rec_vals.append(float(recall_score(y_true, y_pred, zero_division=0)))
        f1_vals.append(float(f1_score(y_true, y_pred, zero_division=0)))
    opt_t = artifacts["optimal_threshold"]
    layout = {**PL,
        "title": {"text": "Threshold Sensitivity", "font": {"color": config.TEXT}},
        "xaxis": {**PL["xaxis"], "title": {"text": "Threshold", "font": {"color": config.MUTED}}},
        "yaxis": {**PL["yaxis"], "title": {"text": "Score", "font": {"color": config.MUTED}}, "range": [0, 1]},
    }
    fig = go.Figure(layout=layout)
    fig.add_trace(go.Scatter(x=thresholds, y=prec_vals, mode="lines",
        line=dict(color=config.BLUE, width=2), name="Precision"))
    fig.add_trace(go.Scatter(x=thresholds, y=rec_vals, mode="lines",
        line=dict(color=config.GREEN, width=2), name="Recall"))
    fig.add_trace(go.Scatter(x=thresholds, y=f1_vals, mode="lines",
        line=dict(color=config.YELLOW, width=2), name="F1"))
    fig.add_vline(x=opt_t, line=dict(color=config.ACCENT, width=1, dash="dash"),
        annotation_text="Optimal", annotation_font_color=config.ACCENT)
    return fig


def build_amount_distribution(df: pd.DataFrame) -> go.Figure:
    """Build overlaid fraud vs legit transaction amount histogram (log-scale x)."""
    fraud = df[df["Class"] == 1]["Amount"]
    n_legit_sample = min(10000, int((df["Class"] == 0).sum()))
    legit = df[df["Class"] == 0]["Amount"].sample(n=n_legit_sample, random_state=42)
    layout = {**PL,
        "title": {"text": "Transaction Amount Distribution", "font": {"color": config.TEXT}},
        "xaxis": {**PL["xaxis"], "type": "log",
                   "title": {"text": "Amount (log scale)", "font": {"color": config.MUTED}}},
        "yaxis": {**PL["yaxis"], "title": {"text": "Count", "font": {"color": config.MUTED}}},
        "barmode": "overlay",
    }
    fig = go.Figure(layout=layout)
    fig.add_trace(go.Histogram(x=legit, name="Legit",
        marker_color="rgba(59,130,246,0.5)", nbinsx=80, opacity=0.7))
    fig.add_trace(go.Histogram(x=fraud, name="Fraud",
        marker_color="rgba(239,68,68,0.8)", nbinsx=80, opacity=0.9))
    return fig


def build_fraud_by_time(df: pd.DataFrame) -> go.Figure:
    """Build fraud rate by hour-of-day bar chart."""
    df2 = df.copy()
    max_time = df2["Time"].max()
    df2["hour"] = (
        (df2["Time"] / max_time * config.TIME_BUCKET_HOURS)
        .astype(int).clip(0, config.TIME_BUCKET_HOURS - 1)
    )
    grouped = df2.groupby("hour")["Class"].agg(["mean", "sum", "count"]).reset_index()
    grouped.columns = ["hour", "fraud_rate", "fraud_count", "total"]
    median_rate = grouped["fraud_rate"].median()
    colors = [config.RED if r > median_rate else config.BLUE for r in grouped["fraud_rate"]]
    layout = {**PL,
        "title": {"text": "Fraud Rate by Time Bucket", "font": {"color": config.TEXT}},
        "xaxis": {**PL["xaxis"], "title": {"text": "Time Bucket", "font": {"color": config.MUTED}}},
        "yaxis": {**PL["yaxis"], "title": {"text": "Fraud Rate", "font": {"color": config.MUTED}}, "tickformat": ".3%"},
    }
    fig = go.Figure(layout=layout)
    fig.add_trace(go.Bar(
        x=grouped["hour"], y=grouped["fraud_rate"],
        marker_color=colors, name="Fraud Rate",
        hovertemplate="Hour: %{x}<br>Fraud Rate: %{y:.3%}<extra></extra>",
    ))
    return fig


def build_feature_box_plots(df: pd.DataFrame, top_features: list[str]) -> go.Figure:
    """Build side-by-side box plots for top discriminative features."""
    fraud = df[df["Class"] == 1]
    n_legit = min(5000, int((df["Class"] == 0).sum()))
    legit = df[df["Class"] == 0].sample(n=n_legit, random_state=42)
    layout = {**PL,
        "title": {"text": "Top Features: Fraud vs Legit", "font": {"color": config.TEXT}},
        "xaxis": {**PL["xaxis"], "title": {"text": "Feature", "font": {"color": config.MUTED}}},
        "yaxis": {**PL["yaxis"], "title": {"text": "Value", "font": {"color": config.MUTED}}},
        "boxmode": "group",
    }
    fig = go.Figure(layout=layout)
    fig.add_trace(go.Box(
        x=[f for f in top_features for _ in range(len(legit))],
        y=legit[top_features].values.flatten().tolist(),
        name="Legit", marker_color="rgba(59,130,246,0.7)", boxpoints=False,
    ))
    fig.add_trace(go.Box(
        x=[f for f in top_features for _ in range(len(fraud))],
        y=fraud[top_features].values.flatten().tolist(),
        name="Fraud", marker_color="rgba(239,68,68,0.7)", boxpoints=False,
    ))
    return fig


def build_fraud_scatter(df: pd.DataFrame, artifacts: dict) -> go.Figure:
    """Build fraud transactions scatter: Time vs Amount, colored by ensemble score."""
    from model import predict_batch
    fraud_df = df[df["Class"] == 1].copy()
    if len(fraud_df) == 0:
        return _empty_figure("Fraud Amount vs Time")
    feature_names: list[str] = artifacts["feature_names"]
    try:
        scores = predict_batch(artifacts, fraud_df[feature_names])
    except Exception as exc:
        logger.warning("predict_batch failed in fraud scatter: %s", exc)
        scores = np.zeros(len(fraud_df))
    layout = {**PL,
        "title": {"text": "Fraud Transactions: Time vs Amount", "font": {"color": config.TEXT}},
        "xaxis": {**PL["xaxis"], "title": {"text": "Time (s)", "font": {"color": config.MUTED}}},
        "yaxis": {**PL["yaxis"], "title": {"text": "Amount", "font": {"color": config.MUTED}}},
    }
    fig = go.Figure(layout=layout)
    colorscale = [
        [0.0, "rgba(59,130,246,1)"],
        [0.5, "rgba(249,115,22,1)"],
        [1.0, "rgba(239,68,68,1)"],
    ]
    fig.add_trace(go.Scatter(
        x=fraud_df["Time"].tolist(),
        y=fraud_df["Amount"].tolist(),
        mode="markers",
        marker=dict(
            color=scores.tolist(),
            colorscale=colorscale,
            size=7, opacity=0.8,
            colorbar=dict(title="Score", tickfont=dict(color=config.TEXT)),
            showscale=True,
        ),
        name="Fraud",
    ))
    return fig


def build_shap_global_importance(shap_data: dict) -> go.Figure:
    """Build global SHAP feature importance horizontal bar chart."""
    shap_vals = np.array(shap_data["shap_values"])
    feature_names: list[str] = shap_data["feature_names"]
    mean_abs = np.abs(shap_vals).mean(axis=0)
    indices = np.argsort(mean_abs)[-config.SHAP_GLOBAL_TOP_N:]
    sorted_names = [feature_names[i] for i in indices]
    sorted_vals = mean_abs[indices].tolist()
    layout = {**PL,
        "title": {"text": "Global Feature Importance (mean |SHAP|)", "font": {"color": config.TEXT}},
        "xaxis": {**PL["xaxis"], "title": {"text": "mean(|SHAP value|)", "font": {"color": config.MUTED}}},
        "margin": {**PL["margin"], "l": 80},
    }
    fig = go.Figure(layout=layout)
    colorscale = [[0, "rgba(59,130,246,0.7)"], [1, "rgba(124,58,237,1)"]]
    fig.add_trace(go.Bar(
        x=sorted_vals, y=sorted_names, orientation="h",
        marker=dict(color=sorted_vals, colorscale=colorscale),
        name="Importance",
    ))
    return fig


def build_shap_beeswarm(shap_data: dict) -> go.Figure:
    """Build SHAP beeswarm: top 10 features, jittered scatter colored by feature value."""
    shap_vals = np.array(shap_data["shap_values"])
    X_sample: pd.DataFrame = shap_data["X_sample"]
    feature_names: list[str] = shap_data["feature_names"]
    mean_abs = np.abs(shap_vals).mean(axis=0)
    top_indices = np.argsort(mean_abs)[-config.SHAP_BEESWARM_TOP_N:][::-1]
    layout = {**PL,
        "title": {"text": "SHAP Beeswarm (top 10 features)", "font": {"color": config.TEXT}},
        "xaxis": {**PL["xaxis"], "title": {"text": "SHAP Value", "font": {"color": config.MUTED}}},
        "yaxis": {**PL["yaxis"], "title": {"text": "Feature", "font": {"color": config.MUTED}}},
    }
    fig = go.Figure(layout=layout)
    rng = np.random.default_rng(42)
    div_colorscale = [
        [0.0, "rgba(59,130,246,1)"],
        [0.5, "rgba(200,200,200,0.5)"],
        [1.0, "rgba(239,68,68,1)"],
    ]
    for rank, feat_idx in enumerate(top_indices):
        fname = feature_names[feat_idx]
        n_pts = min(config.SHAP_BEESWARM_SAMPLE, shap_vals.shape[0])
        sample_idx = rng.choice(shap_vals.shape[0], n_pts, replace=False)
        sv = shap_vals[sample_idx, feat_idx]
        fv = X_sample.iloc[sample_idx][fname].values
        jitter = rng.uniform(-0.3, 0.3, size=n_pts)
        fv_norm = (fv - fv.min()) / (fv.max() - fv.min() + 1e-8)
        hover_text = [f"{v:.4f}" for v in fv]
        fig.add_trace(go.Scatter(
            x=sv.tolist(),
            y=(rank + jitter).tolist(),
            mode="markers",
            marker=dict(
                color=fv_norm.tolist(),
                colorscale=div_colorscale,
                size=4, opacity=0.7,
            ),
            name=fname,
            showlegend=False,
            text=hover_text,
            hovertemplate=fname + "<br>SHAP: %{x:.4f}<br>Val: %{text}<extra></extra>",
        ))
    tick_labels = [feature_names[i] for i in top_indices]
    fig.update_layout(yaxis=dict(
        tickvals=list(range(len(top_indices))),
        ticktext=tick_labels,
        gridcolor="rgba(255,255,255,0.05)",
        tickfont=dict(color=config.MUTED),
    ))
    return fig


def build_shap_feature_detail(
    shap_data: dict,
    feature_name: str,
    df: pd.DataFrame,
) -> go.Figure:
    """Build violin plot of SHAP values for selected feature: fraud vs legit split."""
    shap_vals = np.array(shap_data["shap_values"])
    X_sample: pd.DataFrame = shap_data["X_sample"]
    feature_names: list[str] = shap_data["feature_names"]
    if feature_name not in feature_names:
        return _empty_figure(f"Feature not found: {feature_name}")
    feat_idx = feature_names.index(feature_name)
    sv = shap_vals[:, feat_idx]
    sample_indices = X_sample.index
    try:
        y_labels = df.loc[sample_indices, "Class"].values
    except KeyError:
        y_labels = np.zeros(len(sv), dtype=int)
    fraud_mask = y_labels == 1
    legit_mask = y_labels == 0
    layout = {**PL,
        "title": {"text": f"SHAP Distribution: {feature_name}", "font": {"color": config.TEXT}},
        "xaxis": {**PL["xaxis"], "title": {"text": "Class", "font": {"color": config.MUTED}}},
        "yaxis": {**PL["yaxis"], "title": {"text": "SHAP Value", "font": {"color": config.MUTED}}},
        "violinmode": "group",
    }
    fig = go.Figure(layout=layout)
    if legit_mask.any():
        fig.add_trace(go.Violin(
            x=["Legit"] * legit_mask.sum(),
            y=sv[legit_mask].tolist(),
            name="Legit", fillcolor="rgba(59,130,246,0.4)",
            line_color=config.BLUE, box_visible=True, meanline_visible=True,
        ))
    if fraud_mask.any():
        fig.add_trace(go.Violin(
            x=["Fraud"] * fraud_mask.sum(),
            y=sv[fraud_mask].tolist(),
            name="Fraud", fillcolor="rgba(239,68,68,0.4)",
            line_color=config.RED, box_visible=True, meanline_visible=True,
        ))
    return fig


def build_alert_score_histogram(alerts: list[dict]) -> go.Figure:
    """Build score distribution histogram for alert center, colored by actual label."""
    if not alerts:
        return _empty_figure("Alert Score Distribution")
    fraud_scores = [r["score"] for r in alerts if r.get("actual") == 1]
    fp_scores = [r["score"] for r in alerts if r.get("actual") == 0]
    layout = {**PL,
        "title": {"text": "Alert Score Distribution", "font": {"color": config.TEXT}},
        "xaxis": {**PL["xaxis"], "title": {"text": "Ensemble Score", "font": {"color": config.MUTED}}, "range": [0, 1]},
        "yaxis": {**PL["yaxis"], "title": {"text": "Count", "font": {"color": config.MUTED}}},
        "barmode": "overlay",
    }
    fig = go.Figure(layout=layout)
    if fraud_scores:
        fig.add_trace(go.Histogram(x=fraud_scores, name="True Fraud",
            marker_color="rgba(239,68,68,0.8)", nbinsx=30, opacity=0.9))
    if fp_scores:
        fig.add_trace(go.Histogram(x=fp_scores, name="False Positive",
            marker_color="rgba(249,115,22,0.7)", nbinsx=30, opacity=0.7))
    return fig
