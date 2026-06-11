"""dashboard.py - Main Dash application for the Real-Time Fraud Detection Simulator."""
from __future__ import annotations
import logging
import os
from typing import Any

import dash
import dash_bootstrap_components as dbc
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from dash import Input, Output, State, dcc, html

import charts
import config
import model as mdl
import simulator as sim
from data_loader import load_data

logger = logging.getLogger(__name__)


# ===========================================================================
# Module-level startup: load data, train if needed, load artifacts
# ===========================================================================

logger.info("Loading dataset...")
df_full: pd.DataFrame = load_data()

if not os.path.exists(config.MODEL_PATH):
    logger.info("No saved model found - training from scratch.")
    mdl.train_and_save(df_full)
else:
    logger.info("Saved model found at %s - skipping training.", config.MODEL_PATH)

logger.info("Loading artifacts...")
ARTIFACTS: dict[str, Any] = mdl.load_artifacts()

_feature_names: list[str] = ARTIFACTS["feature_names"]

X_test: pd.DataFrame = ARTIFACTS["X_test"]
y_test: pd.Series = pd.Series(ARTIFACTS["y_test"]).reset_index(drop=True)

METRICS: dict[str, Any] = mdl.get_metrics(ARTIFACTS)
OPTIMAL_THRESHOLD: float = ARTIFACTS["optimal_threshold"]

# Top features by SHAP for pattern tab
_shap_vals = np.array(ARTIFACTS["shap_values"])
_mean_abs = np.abs(_shap_vals).mean(axis=0)
_top_feat_indices = np.argsort(_mean_abs)[-config.PATTERN_TOP_FEATURES:]
TOP_FEATURES: list[str] = [_feature_names[i] for i in _top_feat_indices]

logger.info(
    "Startup complete. Rows: %d | Test: %d | Threshold: %.4f | AUC-ROC: %.4f",
    len(df_full), len(X_test), OPTIMAL_THRESHOLD, METRICS["auc_roc"],
)


# ===========================================================================
# App initialization
# ===========================================================================

app = dash.Dash(
    __name__,
    external_stylesheets=[dbc.themes.CYBORG],
    suppress_callback_exceptions=True,
    title=config.APP_TITLE,
)
server = app.server


# ===========================================================================
# Reusable component builders
# ===========================================================================

def _kpi_card(card_id: str, label: str, value: str = "--", color: str = config.ACCENT) -> dbc.Card:
    """Build a KPI metric card component."""
    return dbc.Card(
        dbc.CardBody([
            html.P(label, className="mb-1", style={"color": config.MUTED, "fontSize": "0.75rem", "textTransform": "uppercase", "letterSpacing": "0.05em"}),
            html.H4(id=card_id, children=value, style={"color": color, "fontWeight": "700", "marginBottom": "0"}),
        ]),
        style={"background": config.CARD_BG, "border": f"1px solid {config.BORDER}", "borderRadius": "8px"},
        className="mb-2",
    )


def _metric_card(label: str, value: str, color: str = config.TEXT) -> dbc.Card:
    """Build a static metric display card (no ID, used in performance tab)."""
    return dbc.Card(
        dbc.CardBody([
            html.P(label, className="mb-1", style={"color": config.MUTED, "fontSize": "0.75rem", "textTransform": "uppercase"}),
            html.H3(value, style={"color": color, "fontWeight": "700", "marginBottom": "0"}),
        ]),
        style={"background": config.CARD_BG, "border": f"1px solid {config.BORDER}", "borderRadius": "8px"},
    )


def _badge(text: str, color: str) -> html.Span:
    """Build a small colored inline badge."""
    return html.Span(text, style={
        "background": color, "color": "#fff",
        "padding": "2px 8px", "borderRadius": "4px",
        "fontSize": "0.7rem", "fontWeight": "600",
    })


def _graph(graph_id: str, height: int = 320) -> dcc.Graph:
    """Build a dcc.Graph with consistent config."""
    return dcc.Graph(
        id=graph_id,
        config={"displayModeBar": False},
        style={"height": f"{height}px"},
    )


# ===========================================================================
# Tab content builders
# ===========================================================================

def _build_stream_tab() -> html.Div:
    """Build Tab 1: Live Transaction Stream layout."""
    return html.Div([
        dbc.Row([
            dbc.Col([
                dbc.Button("Play", id="play-pause-btn", color="success", size="sm",
                    style={"minWidth": "80px"}),
            ], width="auto"),
            dbc.Col([
                dbc.Select(
                    id="speed-select",
                    options=[{"label": str(s) + "x", "value": s} for s in config.SPEED_OPTIONS],
                    value=config.SPEED_OPTIONS[0],
                    style={"background": config.CARD_BG, "color": config.TEXT,
                           "border": "1px solid " + config.BORDER, "width": "100px"},
                ),
            ], width="auto"),
            dbc.Col([
                html.Label("Threshold", style={"color": config.MUTED, "fontSize": "0.8rem"}),
                dcc.Slider(
                    id="threshold-slider",
                    min=0.1, max=0.9, step=0.01,
                    value=OPTIMAL_THRESHOLD,
                    marks={0.1: "0.1", 0.5: "0.5", 0.9: "0.9"},
                    tooltip={"placement": "bottom", "always_visible": True},
                ),
            ], width=4),
            dbc.Col([
                dbc.Button("Reset", id="reset-btn", color="secondary", size="sm"),
            ], width="auto"),
        ], align="center", className="mb-3 g-2"),
        dbc.Row([
            dbc.Col(_kpi_card("stream-kpi-processed", "Transactions Processed", color=config.BLUE), width=3),
            dbc.Col(_kpi_card("stream-kpi-fraud", "Fraud Detected", color=config.RED), width=3),
            dbc.Col(_kpi_card("stream-kpi-fpr", "False Positive Rate", color=config.ORANGE), width=3),
            dbc.Col(_kpi_card("stream-kpi-precision", "Precision", color=config.GREEN), width=3),
        ], className="mb-3"),
        dbc.Card([
            dbc.CardHeader(
                html.H6("Live Transaction Feed", className="mb-0", style={"color": config.TEXT}),
                style={"background": config.CARD_BG, "border": "1px solid " + config.BORDER},
            ),
            dbc.CardBody(
                html.Div(id="stream-table", style={"maxHeight": "300px", "overflowY": "auto"}),
                style={"padding": "8px", "background": config.CARD_BG},
            ),
        ], style={"border": "1px solid " + config.BORDER, "marginBottom": "16px"}),
        dbc.Row([
            dbc.Col(_graph("stream-fraud-chart", height=250), width=6),
            dbc.Col(_graph("stream-fpr-chart", height=250), width=6),
        ]),
    ], style={"padding": "16px"})


def _build_performance_tab() -> html.Div:
    """Build Tab 2: Model Performance layout."""
    m = METRICS
    acc_str = "{:.4f}".format(m.get("accuracy", 0))
    prec_str = "{:.4f}".format(m.get("precision", 0))
    rec_str = "{:.4f}".format(m.get("recall", 0))
    f1_str = "{:.4f}".format(m.get("f1", 0))
    roc_str = "{:.4f}".format(m.get("auc_roc", 0))
    pr_str = "{:.4f}".format(m.get("auc_pr", 0))
    metric_cards = [
        ("Accuracy", acc_str, config.GREEN),
        ("Precision", prec_str, config.BLUE),
        ("Recall", rec_str, config.YELLOW),
        ("F1 Score", f1_str, config.ACCENT),
        ("AUC-ROC", roc_str, config.ORANGE),
        ("AUC-PR", pr_str, config.RED),
    ]
    return html.Div([
        dbc.Row([
            dbc.Col(_metric_card(label, val, color), width=2)
            for label, val, color in metric_cards
        ], className="mb-3"),
        dbc.Row([
            dbc.Col(dcc.Graph(id="roc-chart", config={"displayModeBar": False}), width=6),
            dbc.Col(dcc.Graph(id="pr-chart", config={"displayModeBar": False}), width=6),
        ], className="mb-3"),
        dbc.Row([
            dbc.Col(dcc.Graph(id="confusion-matrix", config={"displayModeBar": False}), width=5),
            dbc.Col(dcc.Graph(id="threshold-sensitivity", config={"displayModeBar": False}), width=7),
        ]),
    ], style={"padding": "16px"})


def _build_pattern_tab() -> html.Div:
    """Build Tab 3: Fraud Pattern Analysis layout."""
    return html.Div([
        dbc.Row([
            dbc.Col(dcc.Graph(id="amount-dist", config={"displayModeBar": False}), width=6),
            dbc.Col(dcc.Graph(id="time-fraud-rate", config={"displayModeBar": False}), width=6),
        ], className="mb-3"),
        dbc.Row([
            dbc.Col(dcc.Graph(id="feature-box", config={"displayModeBar": False}), width=7),
            dbc.Col(dcc.Graph(id="fraud-scatter", config={"displayModeBar": False}), width=5),
        ]),
    ], style={"padding": "16px"})


def _build_shap_tab() -> html.Div:
    """Build Tab 4: SHAP Explainability layout."""
    feature_names = ARTIFACTS["feature_names"]
    dropdown_options = [{"label": f, "value": f} for f in feature_names]
    return html.Div([
        dbc.Row([
            dbc.Col(dcc.Graph(id="shap-global", config={"displayModeBar": False}), width=5),
            dbc.Col(dcc.Graph(id="shap-beeswarm", config={"displayModeBar": False}), width=7),
        ], className="mb-3"),
        dbc.Row([
            dbc.Col([
                html.Label("Select Feature:", style={"color": config.MUTED, "fontSize": "0.85rem"}),
                dcc.Dropdown(
                    id="shap-feature-select",
                    options=dropdown_options,
                    value=feature_names[1] if len(feature_names) > 1 else feature_names[0],
                    clearable=False,
                    style={"background": config.CARD_BG, "color": config.TEXT},
                ),
                dcc.Graph(id="shap-feature-detail", config={"displayModeBar": False}),
            ], width=12),
        ]),
    ], style={"padding": "16px"})


def _build_alert_tab() -> html.Div:
    """Build Tab 5: Alert Center layout."""
    return html.Div([
        dbc.Row([
            dbc.Col(_kpi_card("alert-kpi-total", "Total Alerts (24h)", color=config.BLUE), width=3),
            dbc.Col(_kpi_card("alert-kpi-high", "High Confidence (>0.8)", color=config.RED), width=3),
            dbc.Col(_kpi_card("alert-kpi-medium", "Medium Confidence (0.5-0.8)", color=config.ORANGE), width=3),
            dbc.Col(_kpi_card("alert-kpi-fp", "False Positives", color=config.YELLOW), width=3),
        ], className="mb-3"),
        dbc.Card([
            dbc.CardHeader(
                html.H6("Alert Feed - All Predicted Fraud Events", className="mb-0",
                    style={"color": config.TEXT}),
                style={"background": config.CARD_BG, "border": "1px solid " + config.BORDER},
            ),
            dbc.CardBody(
                html.Div(id="alert-table",
                    style={"maxHeight": "350px", "overflowY": "auto"}),
                style={"padding": "8px", "background": config.CARD_BG},
            ),
        ], style={"border": "1px solid " + config.BORDER, "marginBottom": "16px"}),
        dcc.Graph(id="alert-score-hist", config={"displayModeBar": False}),
    ], style={"padding": "16px"})


# ===========================================================================
# App layout
# ===========================================================================

app.layout = html.Div([
    # Stores and interval
    dcc.Store(id="stream-state", data=sim.init_stream_state()),
    dcc.Interval(id="stream-interval", interval=config.STREAM_INTERVAL_MS, disabled=True),

    # Header
    html.Div([
        dbc.Row([
            dbc.Col([
                html.H2(config.APP_TITLE, style={
                    "color": config.TEXT, "fontWeight": "700",
                    "marginBottom": "4px", "fontSize": "1.5rem",
                }),
                html.P(
                    "Ensemble Model: XGBoost + Isolation Forest | SHAP Explainability | 284,807 Transactions",
                    style={"color": config.MUTED, "fontSize": "0.85rem", "marginBottom": "0"},
                ),
            ], width=10),
            dbc.Col([
                html.Span(
                    "Model Loaded",
                    style={
                        "background": config.GREEN, "color": "#fff",
                        "padding": "4px 12px", "borderRadius": "12px",
                        "fontSize": "0.75rem", "fontWeight": "600",
                    },
                ),
            ], width=2, className="d-flex align-items-center justify-content-end"),
        ]),
    ], style={
        "background": "linear-gradient(135deg, #0a0a1a 0%, #1a0a2e 50%, #0a0a1a 100%)",
        "borderBottom": "1px solid " + config.BORDER,
        "padding": "16px 24px",
    }),

    # Tabs
    dbc.Tabs([
        dbc.Tab(label="Live Stream", tab_id="tab-stream",
            label_style={"color": config.MUTED},
            active_label_style={"color": config.ACCENT}),
        dbc.Tab(label="Model Performance", tab_id="tab-performance",
            label_style={"color": config.MUTED},
            active_label_style={"color": config.ACCENT}),
        dbc.Tab(label="Fraud Patterns", tab_id="tab-patterns",
            label_style={"color": config.MUTED},
            active_label_style={"color": config.ACCENT}),
        dbc.Tab(label="SHAP Explainability", tab_id="tab-shap",
            label_style={"color": config.MUTED},
            active_label_style={"color": config.ACCENT}),
        dbc.Tab(label="Alert Center", tab_id="tab-alerts",
            label_style={"color": config.MUTED},
            active_label_style={"color": config.ACCENT}),
    ], id="tabs", active_tab="tab-stream",
        style={"background": config.BG, "borderBottom": "1px solid " + config.BORDER, "padding": "0 16px"}),

    # Tab content container
    html.Div(id="tab-content", style={"background": config.BG, "minHeight": "calc(100vh - 140px)"}),

], style={"background": config.BG, "minHeight": "100vh", "fontFamily": "Inter, system-ui, sans-serif"})


# ===========================================================================
# Callbacks
# ===========================================================================

@app.callback(
    Output("tab-content", "children"),
    Input("tabs", "active_tab"),
)
def render_tab(active_tab: str) -> html.Div:
    """Render the appropriate tab content based on active tab selection."""
    if active_tab == "tab-stream":
        return _build_stream_tab()
    if active_tab == "tab-performance":
        return _build_performance_tab()
    if active_tab == "tab-patterns":
        return _build_pattern_tab()
    if active_tab == "tab-shap":
        return _build_shap_tab()
    if active_tab == "tab-alerts":
        return _build_alert_tab()
    return html.Div("Unknown tab", style={"color": config.MUTED})


@app.callback(
    Output("stream-interval", "disabled"),
    Output("play-pause-btn", "children"),
    Input("play-pause-btn", "n_clicks"),
    State("stream-interval", "disabled"),
    prevent_initial_call=True,
)
def toggle_stream(n_clicks: int | None, is_disabled: bool) -> tuple[bool, str]:
    """Toggle the stream interval between running and paused."""
    if n_clicks is None:
        return True, "Play"
    new_disabled = not is_disabled
    label = "Pause" if not new_disabled else "Play"
    return new_disabled, label


@app.callback(
    Output("stream-state", "data", allow_duplicate=True),
    Input("reset-btn", "n_clicks"),
    prevent_initial_call=True,
)
def reset_stream(n_clicks: int | None) -> dict:
    """Reset stream state back to initial values."""
    logger.info("Stream reset requested.")
    return sim.init_stream_state()


def _fmt_amount(amount: float) -> str:
    """Format amount as dollar string."""
    return chr(36) + "{:.2f}".format(amount)


def _build_stream_table(buffer: list[dict], threshold: float):
    """Build the live transaction HTML table from the current buffer."""
    rows = list(reversed(buffer[-config.STREAM_TABLE_ROWS:]))
    header_cells = [html.Th(x) for x in [
        "#", "Time(s)", "Amount", "Score", "XGB", "ISO", "Predicted", "Actual", "OK?",
    ]]
    header = html.Thead(html.Tr(header_cells, style={
        "color": config.MUTED, "fontSize": "0.75rem",
        "borderBottom": "1px solid " + config.BORDER,
    }))
    table_rows = []
    for r in rows:
        predicted = r.get("predicted", 0)
        actual = r.get("actual", 0)
        correct = r.get("correct", True)
        score = r.get("score", 0.0)
        if predicted == 1 and actual == 1:
            row_style = {"background": "rgba(34,197,94,0.12)"}
        elif predicted == 1 and actual == 0:
            row_style = {"background": "rgba(249,115,22,0.12)"}
        elif predicted == 1:
            row_style = {"background": "rgba(239,68,68,0.10)"}
        else:
            row_style = {}
        pred_label = "FRAUD" if predicted == 1 else "LEGIT"
        pred_color = config.RED if predicted == 1 else config.GREEN
        pred_badge = html.Span(pred_label, style={
            "background": pred_color, "color": "#fff",
            "padding": "1px 6px", "borderRadius": "3px",
            "fontSize": "0.65rem", "fontWeight": "600",
        })
        act_label = "FRAUD" if actual == 1 else "LEGIT"
        act_bg = config.RED if actual == 1 else "rgba(255,255,255,0.1)"
        act_badge = html.Span(act_label, style={
            "background": act_bg, "color": "#fff",
            "padding": "1px 6px", "borderRadius": "3px", "fontSize": "0.65rem",
        })
        ok_icon = html.Span("Y" if correct else "N", style={
            "color": config.GREEN if correct else config.RED, "fontWeight": "700",
        })
        score_color = config.RED if score > threshold else config.TEXT
        table_rows.append(html.Tr([
            html.Td(str(r.get("idx", 0)), style={"color": config.MUTED, "fontSize": "0.75rem"}),
            html.Td("{:.0f}".format(r.get("time", 0)), style={"color": config.TEXT, "fontSize": "0.8rem"}),
            html.Td(_fmt_amount(r.get("amount", 0)), style={"color": config.TEXT, "fontSize": "0.8rem"}),
            html.Td("{:.4f}".format(score), style={"color": score_color, "fontWeight": "600", "fontSize": "0.8rem"}),
            html.Td("{:.3f}".format(r.get("xgb_score", 0)), style={"color": config.MUTED, "fontSize": "0.75rem"}),
            html.Td("{:.3f}".format(r.get("iso_score", 0)), style={"color": config.MUTED, "fontSize": "0.75rem"}),
            html.Td(pred_badge), html.Td(act_badge), html.Td(ok_icon),
        ], style=row_style))
    return html.Table([header, html.Tbody(table_rows)], style={
        "width": "100%", "borderCollapse": "collapse",
        "color": config.TEXT, "fontSize": "0.8rem",
    })


@app.callback(
    Output("stream-state", "data"),
    Output("stream-kpi-processed", "children"),
    Output("stream-kpi-fraud", "children"),
    Output("stream-kpi-fpr", "children"),
    Output("stream-kpi-precision", "children"),
    Output("stream-table", "children"),
    Output("stream-fraud-chart", "figure"),
    Output("stream-fpr-chart", "figure"),
    Input("stream-interval", "n_intervals"),
    State("stream-state", "data"),
    State("threshold-slider", "value"),
    State("speed-select", "value"),
    prevent_initial_call=True,
)
def stream_tick(
    n_intervals: int,
    state: dict,
    threshold: float,
    speed: int,
) -> tuple:
    """Main simulation loop: advance stream, update all stream outputs."""
    if state is None:
        state = sim.init_stream_state()
    try:
        n = int(speed) if speed else config.SPEED_OPTIONS[0]
    except (ValueError, TypeError):
        n = config.SPEED_OPTIONS[0]
    if threshold is None:
        threshold = OPTIMAL_THRESHOLD

    state = sim.advance_stream(state, ARTIFACTS, X_test, y_test, n)

    tp = state["tp"]
    fp = state["fp"]
    tn = state["tn"]
    fn = state["fn"]
    total = tp + fp + tn + fn
    fraud_detected = tp + fp
    fraud_pct = (fraud_detected / max(total, 1)) * 100
    fpr_pct = (fp / max(fp + tn, 1)) * 100
    precision_val = tp / max(tp + fp, 1)

    kpi_processed = str(total)
    kpi_fraud = "{:d} ({:.2f}%)".format(fraud_detected, fraud_pct)
    kpi_fpr = "{:.3f}%".format(fpr_pct)
    kpi_precision = "{:.4f}".format(precision_val)

    table_component = _build_stream_table(state["buffer"], threshold)
    fraud_chart = charts.build_stream_fraud_chart(state["fraud_history"])
    fpr_chart = charts.build_stream_fpr_chart(state["fpr_history"])

    return (
        state, kpi_processed, kpi_fraud, kpi_fpr, kpi_precision,
        table_component, fraud_chart, fpr_chart,
    )


@app.callback(
    Output("roc-chart", "figure"),
    Output("pr-chart", "figure"),
    Output("confusion-matrix", "figure"),
    Output("threshold-sensitivity", "figure"),
    Input("tabs", "active_tab"),
)
def update_performance_tab(active_tab: str) -> tuple:
    """Populate all performance tab charts when the tab is selected."""
    empty = go.Figure(layout={**config.BASE_LAYOUT})
    if active_tab != "tab-performance":
        return empty, empty, empty, empty
    try:
        roc = charts.build_roc_curve(METRICS)
        pr = charts.build_pr_curve(METRICS)
        cm = charts.build_confusion_matrix(METRICS)
        ts = charts.build_threshold_sensitivity(ARTIFACTS)
        return roc, pr, cm, ts
    except Exception as exc:
        logger.error("Performance tab error: %s", exc)
        return empty, empty, empty, empty


@app.callback(
    Output("amount-dist", "figure"),
    Output("time-fraud-rate", "figure"),
    Output("feature-box", "figure"),
    Output("fraud-scatter", "figure"),
    Input("tabs", "active_tab"),
)
def update_pattern_tab(active_tab: str) -> tuple:
    """Populate all pattern analysis charts when the tab is selected."""
    empty = go.Figure(layout={**config.BASE_LAYOUT})
    if active_tab != "tab-patterns":
        return empty, empty, empty, empty
    try:
        amount_fig = charts.build_amount_distribution(df_full)
        time_fig = charts.build_fraud_by_time(df_full)
        box_fig = charts.build_feature_box_plots(df_full, TOP_FEATURES)
        scatter_fig = charts.build_fraud_scatter(df_full, ARTIFACTS)
        return amount_fig, time_fig, box_fig, scatter_fig
    except Exception as exc:
        logger.error("Pattern tab error: %s", exc)
        return empty, empty, empty, empty


@app.callback(
    Output("shap-global", "figure"),
    Output("shap-beeswarm", "figure"),
    Input("tabs", "active_tab"),
)
def update_shap_tab(active_tab: str) -> tuple:
    """Populate SHAP charts when the SHAP tab is selected."""
    empty = go.Figure(layout={**config.BASE_LAYOUT})
    if active_tab != "tab-shap":
        return empty, empty
    try:
        global_fig = charts.build_shap_global_importance(ARTIFACTS)
        beeswarm_fig = charts.build_shap_beeswarm(ARTIFACTS)
        return global_fig, beeswarm_fig
    except Exception as exc:
        logger.error("SHAP tab error: %s", exc)
        return empty, empty


@app.callback(
    Output("shap-feature-detail", "figure"),
    Input("shap-feature-select", "value"),
)
def update_shap_detail(feature_name: str) -> go.Figure:
    """Update SHAP feature detail violin plot when dropdown selection changes."""
    if not feature_name:
        return go.Figure(layout={**config.BASE_LAYOUT})
    try:
        return charts.build_shap_feature_detail(ARTIFACTS, feature_name, df_full)
    except Exception as exc:
        logger.error("SHAP detail error for %s: %s", feature_name, exc)
        return go.Figure(layout={**config.BASE_LAYOUT})


def _build_alert_table(buffer: list[dict], threshold: float) -> html.Table:
    """Build alert table showing all predicted fraud events sorted by score DESC."""
    alerts = [r for r in buffer if r.get("predicted") == 1]
    alerts = sorted(alerts, key=lambda r: r.get("score", 0), reverse=True)
    if not alerts:
        return html.P("No alerts yet. Start the stream.",
                      style={"color": config.MUTED, "padding": "16px"})
    feature_names: list[str] = ARTIFACTS["feature_names"]
    header = html.Thead(html.Tr([
        html.Th("Time"), html.Th("Amount"), html.Th("Score"),
        html.Th("XGB"), html.Th("ISO"), html.Th("Top Risk Factor"), html.Th("Label"),
    ], style={"color": config.MUTED, "fontSize": "0.75rem",
              "borderBottom": "1px solid " + config.BORDER}))
    rows = []
    # Precompute global top feature once (avoid recomputing per row)
    _shap_global = np.array(ARTIFACTS["shap_values"])
    _mean_abs_global = np.abs(_shap_global).mean(axis=0)
    _top_feat = feature_names[int(np.argmax(_mean_abs_global))]
    for r in alerts:
        # Top risk factor from global SHAP importance (buffer lacks raw features)
        top_feat = _top_feat
        actual = r.get("actual", 0)
        label_badge = html.Span(
            "FRAUD" if actual == 1 else "LEGIT",
            style={"background": config.RED if actual == 1 else config.ORANGE,
                   "color": "#fff", "padding": "1px 6px",
                   "borderRadius": "3px", "fontSize": "0.65rem"},
        )
        rows.append(html.Tr([
            html.Td("{:.0f}".format(r.get("time", 0)),
                    style={"color": config.TEXT, "fontSize": "0.8rem"}),
            html.Td(_fmt_amount(r.get("amount", 0)),
                    style={"color": config.TEXT, "fontSize": "0.8rem"}),
            html.Td("{:.4f}".format(r.get("score", 0)),
                    style={"color": config.RED, "fontWeight": "600", "fontSize": "0.8rem"}),
            html.Td("{:.3f}".format(r.get("xgb_score", 0)),
                    style={"color": config.MUTED, "fontSize": "0.75rem"}),
            html.Td("{:.3f}".format(r.get("iso_score", 0)),
                    style={"color": config.MUTED, "fontSize": "0.75rem"}),
            html.Td(top_feat, style={"color": config.YELLOW, "fontSize": "0.8rem"}),
            html.Td(label_badge),
        ]))
    return html.Table([header, html.Tbody(rows)], style={
        "width": "100%", "borderCollapse": "collapse",
        "color": config.TEXT, "fontSize": "0.8rem",
    })


@app.callback(
    Output("alert-kpi-total", "children"),
    Output("alert-kpi-high", "children"),
    Output("alert-kpi-medium", "children"),
    Output("alert-kpi-fp", "children"),
    Output("alert-table", "children"),
    Output("alert-score-hist", "figure"),
    Input("stream-state", "data"),
    Input("tabs", "active_tab"),
)
def update_alert_tab(state: dict, active_tab: str) -> tuple:
    """Update alert center KPIs and table from stream state."""
    empty_fig = go.Figure(layout={**config.BASE_LAYOUT})
    if active_tab != "tab-alerts" or state is None:
        return "--", "--", "--", "--", html.Div(), empty_fig
    buffer: list[dict] = state.get("buffer", [])
    threshold = OPTIMAL_THRESHOLD
    alerts = [r for r in buffer if r.get("predicted") == 1]
    total = len(alerts)
    high_conf = sum(1 for r in alerts if r.get("score", 0) > config.ALERT_HIGH_CONFIDENCE)
    medium_conf = sum(1 for r in alerts if
        config.ALERT_MEDIUM_CONFIDENCE_LOW <= r.get("score", 0) <= config.ALERT_HIGH_CONFIDENCE)
    false_pos = sum(1 for r in alerts if r.get("actual") == 0)
    try:
        table = _build_alert_table(buffer, threshold)
        hist_fig = charts.build_alert_score_histogram(alerts)
    except Exception as exc:
        logger.error("Alert tab render error: %s", exc)
        table = html.Div()
        hist_fig = empty_fig
    return str(total), str(high_conf), str(medium_conf), str(false_pos), table, hist_fig


# ===========================================================================
# Entry point
# ===========================================================================

if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    logger.info("Starting Fraud Detection Dashboard on http://localhost:%d", config.APP_PORT)
    app.run(debug=False, port=config.APP_PORT, host=config.APP_HOST)

