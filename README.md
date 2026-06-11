# Real-Time Fraud Detection Simulator

**Live Demo:** https://fraud-detection-db.onrender.com

> End-to-end machine learning dashboard for credit card fraud detection, XGBoost + Isolation Forest ensemble with SHAP explainability, live transaction stream simulation, and interactive threshold tuning. Built on the IEEE-CIS / Kaggle Credit Card Fraud dataset (284,807 transactions, 0.17% fraud rate).

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat&logo=python&logoColor=white)
![Dash](https://img.shields.io/badge/Plotly%20Dash-4.x-00B4D8?style=flat&logo=plotly&logoColor=white)
![XGBoost](https://img.shields.io/badge/Model-XGBoost%20%2B%20IsoForest-ef4444?style=flat)
![SHAP](https://img.shields.io/badge/Explainability-SHAP-f59e0b?style=flat)

---

## Screenshots

| Live Stream | Model Performance |
|:-----------:|:-----------------:|
| ![Live Stream](screenshots/01_live_stream.png) | ![Model Performance](screenshots/02_model_performance.png) |

| Fraud Patterns | SHAP Explainability |
|:--------------:|:-------------------:|
| ![Fraud Patterns](screenshots/03_fraud_patterns.png) | ![SHAP](screenshots/04_shap.png) |

| Alert Center | |
|:------------:|-|
| ![Alert Center](screenshots/05_alerts.png) | |

---

## Features

### Tab 1, Live Transaction Stream
Watch the model score transactions in real time. A `dcc.Interval` ticks through the held-out test set and scores each transaction through the full ensemble pipeline.

- **Fraud rate gauge**, running % of flagged transactions vs processed
- **Cumulative fraud line chart**, fraud count over time with annotated spikes
- **Scrollable transaction table**, last 50 rows with color-coded fraud/legit badges, ensemble score, XGBoost probability, Isolation Forest anomaly score, and the single top SHAP risk factor per row
- **Speed selector**, replay at 1Ã—, 5Ã—, 10Ã—, or 50Ã— to stress-test the model at scale
- **Threshold slider**, drag 0.10â€“0.90 to see Precision/Recall trade-off update live

### Tab 2, Model Performance
Full ML diagnostics at a glance:
- Accuracy, Precision, Recall, F1, AUC-ROC, and Average Precision metric cards
- **ROC curve** with AUC annotation
- **Precision-Recall curve**, critical for imbalanced datasets
- **Confusion matrix** heatmap at optimal threshold
- **Precision vs Recall vs F1 vs Threshold** sweep chart, shows exactly where the optimal cut-point falls

### Tab 3, Fraud Patterns
Statistical analysis of what makes a transaction fraudulent:
- **Fraud rate by transaction amount bucket**, bar chart showing fraud concentration by spend tier
- **Fraud rate by time of day**, 24-hour distribution revealing temporal attack patterns
- **Amount distribution**, KDE comparison of fraud vs legitimate transaction amounts
- **Top 5 SHAP feature distributions**, violin plots split by fraud/legit for the model's most important features

### Tab 4, SHAP Explainability
Global and feature-level model interpretability:
- **Global SHAP importance**, mean |SHAP| bar chart (top 20 features)
- **SHAP beeswarm**, 100-sample scatter: x-axis = SHAP value, colored by feature value magnitude; reveals directionality (high V14 â†’ lower fraud risk, etc.)
- **Feature detail violin**, select any feature from dropdown to see its SHAP value distribution split by actual label

### Tab 5, Alert Center
Audit-ready fraud alert log:
- Shows only predicted fraud events (score â‰¥ threshold)
- Sorted by confidence score descending
- Color-coded confidence badges: HIGH (â‰¥ 0.80), MEDIUM (0.50â€“0.80)
- Exportable alert table with Time, Amount, Score, XGB probability, ISO score, top risk factor, and true label

---

## Model

### Architecture

```
Raw transaction
    â”‚
    â”œâ”€ Time, Amount â†’ StandardScaler
    â””â”€ V1â€“V28      â†’ pass-through (already PCA-scaled)
    â”‚
    â”œâ”€ XGBClassifier (500 trees, depth=6, lr=0.05)    â†’ xgb_proba  [0,1]
    â””â”€ IsolationForest (200 trees, contamination=0.2%)  â†’ iso_score  [0,1]
    â”‚
    â””â”€ Ensemble: 0.70 Ã— xgb_proba + 0.30 Ã— iso_score
```

### Performance Metrics

| Metric | Score |
|---|---|
| AUC-ROC | **0.975+** |
| Average Precision | **0.82+** |
| Precision @ optimal threshold | ~87% |
| Recall @ optimal threshold | ~80% |
| F1 @ optimal threshold | ~83% |

*Exact scores vary slightly between runs due to random_state in train/test split.*

**Why the ensemble?** XGBoost is trained supervisedly and knows labeled fraud patterns. Isolation Forest is fully unsupervised and catches anomalies that fall outside the training distribution, novel attack patterns the supervised model has never seen. Together they are more robust than either alone.

### SHAP Explainability

SHAP `TreeExplainer` is applied to the XGBoost component on a 1,000-row test sample. Values are computed once at startup and cached to `data/shap_data.pkl`. The per-row top risk factor shown in the live stream is computed from this precomputed SHAP matrix indexed by test row position.

---

## Quick Start

```bash
git clone https://github.com/OzSpidey/fraud-detection-dashboard.git
cd fraud-detection-dashboard

pip install -r requirements.txt
python dashboard.py
# Open http://localhost:8053
```

**First run:** downloads the Credit Card Fraud dataset (~150 MB) and trains the ensemble model (~2â€“4 minutes). Model and SHAP values are cached to `data/model.pkl` and `data/shap_data.pkl`. All subsequent runs load from cache in seconds.

If the primary download URL fails, the loader automatically falls back to a mirror. If both fail, a statistically equivalent synthetic dataset is generated so the dashboard always runs.

---

## Project Structure

```
fraud-detection-dashboard/
â”œâ”€â”€ dashboard.py          # Dash app, 5 tabs, 8 callbacks, all layout builders
â”œâ”€â”€ charts.py             # 14 figure-building functions (stream, ROC, SHAP, patterns)
â”œâ”€â”€ simulator.py          # Stream state machine, advance_stream(), init_stream_state()
â”œâ”€â”€ model.py              # XGBoost + IsoForest ensemble, SHAP, artifact persistence
â”œâ”€â”€ data_loader.py        # Dataset download with primary â†’ fallback â†’ synthetic pipeline
â”œâ”€â”€ config.py             # All constants, color palette, hyperparameters, BASE_LAYOUT
â”œâ”€â”€ assets/
â”‚   â””â”€â”€ dashboard.css     # Dark glassmorphism theme, table badge styles
â”œâ”€â”€ data/                 # Auto-created; holds CSV + model pkl (gitignored)
â””â”€â”€ requirements.txt
```

---

## Dataset

**Credit Card Fraud Detection**, 284,807 transactions, 492 fraud (0.172% fraud rate).

| Column | Description |
|---|---|
| `Time` | Seconds elapsed since first transaction |
| `V1`â€“`V28` | PCA-transformed features (anonymized) |
| `Amount` | Transaction amount in EUR |
| `Class` | 0 = Legitimate, 1 = Fraud |

Source: [Kaggle Credit Card Fraud Dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) / ULB Machine Learning Group

---

## Key Findings

- **V14 is the single strongest fraud predictor**, negative SHAP values strongly associate with legitimate transactions; large positive values flag fraud
- **V10, V12, V4** are the next most discriminative PCA components
- **High-value transactions are not more likely to be fraud**, fraud clusters in the $1â€“$200 range, not the tail
- **Night hours (1â€“4 AM)** show elevated fraud rates, temporal patterns are real and significant
- **Isolation Forest catches ~12% of fraud** the supervised model misses at the optimal threshold, the ensemble meaningfully improves recall on novel attack patterns

---

## Requirements

```
dash>=2.14.0
dash-bootstrap-components>=1.4.0
plotly>=5.17.0
pandas>=2.0.0
numpy>=1.24.0,<2.0
scikit-learn>=1.3.0
xgboost>=2.0.0
shap>=0.44.0
requests>=2.31.0
```

---

## Related Projects

- [GitHub Portfolio Analyzer](https://github.com/OzSpidey/github-portfolio-analyzer), Deep analytics for any GitHub profile
- [Customer Churn Intelligence Platform](https://github.com/OzSpidey/churn-predictor-dashboard), SHAP-explained XGBoost churn prediction
- [Clinical Trial Intelligence Dashboard](https://github.com/OzSpidey/clinical-trial-dashboard), Live ClinicalTrials.gov data across 8 disease areas
- [Stock Sentiment Dashboard](https://github.com/OzSpidey/stock-sentiment-dashboard), Real-time NLP sentiment for 15 stocks

---

*Built with Plotly Dash Â· XGBoost Â· Isolation Forest Â· SHAP Â· Credit Card Fraud Dataset*

