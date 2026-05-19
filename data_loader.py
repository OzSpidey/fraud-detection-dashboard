"""
data_loader.py - Download or generate the credit card fraud dataset.

Handles primary URL, fallback URL, and synthetic data generation.
"""

from __future__ import annotations

import logging
import math
import os

import numpy as np
import pandas as pd
import requests

import config

logger = logging.getLogger(__name__)


def _download_with_progress(url: str, dest_path: str, chunk_size: int = 1 << 20) -> bool:
    """Download url to dest_path with logged progress bars. Returns True on success."""
    try:
        logger.info("Attempting download from: %s", url)
        with requests.get(url, stream=True, timeout=120) as resp:
            resp.raise_for_status()
            total_bytes = int(resp.headers.get("content-length", 0))
            downloaded = 0
            last_reported_pct = -1
            chunks: list[bytes] = []
            for chunk in resp.iter_content(chunk_size=chunk_size):
                if chunk:
                    chunks.append(chunk)
                    downloaded += len(chunk)
                    if total_bytes:
                        pct = math.floor(downloaded / total_bytes * 100)
                        if pct % 10 == 0 and pct != last_reported_pct:
                            logger.info(
                                "Download progress: %d%%  (%d / %d bytes)",
                                pct, downloaded, total_bytes,
                            )
                            last_reported_pct = pct
            os.makedirs(os.path.dirname(dest_path), exist_ok=True)
            with open(dest_path, "wb") as fh:
                for c in chunks:
                    fh.write(c)
        logger.info("Download complete: %s  (%d bytes)", dest_path, downloaded)
        return True
    except requests.exceptions.RequestException as exc:
        logger.warning("Download failed from %s: %s", url, exc)
        return False


def _generate_synthetic_data() -> pd.DataFrame:
    """Generate synthetic credit card fraud data mirroring real dataset statistics."""
    logger.warning("Both download URLs failed. Generating synthetic dataset.")
    rng = np.random.default_rng(config.RANDOM_STATE)
    n = config.SYNTH_N_ROWS
    n_fraud = int(n * config.SYNTH_FRAUD_RATE)
    n_legit = n - n_fraud

    labels = np.concatenate([
        np.zeros(n_legit, dtype=np.int8),
        np.ones(n_fraud, dtype=np.int8),
    ])
    rng.shuffle(labels)

    time_col = rng.uniform(0, 172_800, size=n)
    v_cols = rng.standard_normal(size=(n, config.SYNTH_N_V_FEATURES))
    raw_amounts = rng.lognormal(mean=3.5, sigma=config.SYNTH_AMOUNT_LOG_SIGMA, size=n)
    amount_col = np.clip(raw_amounts, 0.01, 25_691.16)

    col_names = (
        ["Time"]
        + [f"V{i}" for i in range(1, config.SYNTH_N_V_FEATURES + 1)]
        + ["Amount", "Class"]
    )
    data = np.column_stack([time_col, v_cols, amount_col, labels])
    df = pd.DataFrame(data, columns=col_names)
    df["Class"] = df["Class"].astype(int)
    logger.info(
        "Synthetic dataset generated: %d rows, %d fraud cases", n, n_fraud
    )
    return df


def load_data() -> pd.DataFrame:
    """Load the credit card fraud dataset, downloading or synthesizing as needed."""
    csv_path = config.CSV_PATH

    if os.path.exists(csv_path):
        logger.info("Dataset already present at %s - skipping download.", csv_path)
        try:
            df = pd.read_csv(csv_path)
            logger.info("Loaded %d rows from disk.", len(df))
            return df
        except (OSError, pd.errors.ParserError) as exc:
            logger.error("Failed to read existing CSV (%s). Re-downloading.", exc)

    success = _download_with_progress(config.DATA_URL_PRIMARY, csv_path)

    if not success:
        logger.info("Trying fallback URL.")
        success = _download_with_progress(config.DATA_URL_FALLBACK, csv_path)

    if success:
        try:
            df = pd.read_csv(csv_path)
            logger.info("Dataset loaded: %d rows, %d columns.", len(df), df.shape[1])
            return df
        except (OSError, pd.errors.ParserError) as exc:
            logger.error(
                "Downloaded file could not be parsed (%s). Falling back to synthetic.", exc
            )

    df = _generate_synthetic_data()
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    df.to_csv(csv_path, index=False)
    logger.info("Synthetic dataset saved to %s", csv_path)
    return df
