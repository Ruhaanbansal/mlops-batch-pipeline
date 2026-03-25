"""
MLOps Batch Pipeline — run.py
Trading signal pipeline: loads OHLCV data, computes rolling mean,
generates signals, writes structured metrics, and logs every step.

Usage:
    python run.py --input data.csv --config config.yaml \
                  --output metrics.json --log-file run.log
"""

import argparse
import json
import logging
import sys
import time
import traceback
from typing import Any, Dict

import numpy as np
import pandas as pd
import yaml


# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------

def setup_logging(log_file: str) -> logging.Logger:
    """Configure and return root logger writing to *log_file* and stdout."""
    fmt = "%(asctime)s %(levelname)s %(message)s"
    datefmt = "%Y-%m-%d %H:%M:%S"

    logging.basicConfig(
        level=logging.INFO,
        format=fmt,
        datefmt=datefmt,
        handlers=[
            logging.FileHandler(log_file, mode="w", encoding="utf-8"),
            logging.StreamHandler(sys.stdout),
        ],
    )
    return logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Config helpers
# ---------------------------------------------------------------------------

def load_config(config_path: str) -> Dict[str, Any]:
    """Load YAML config from *config_path* and return as dict.

    Raises:
        FileNotFoundError: if the config file does not exist.
        yaml.YAMLError: if the file cannot be parsed.
    """
    try:
        with open(config_path, "r", encoding="utf-8") as fh:
            config = yaml.safe_load(fh)
    except FileNotFoundError:
        raise FileNotFoundError(f"Config file not found: {config_path}")
    except yaml.YAMLError as exc:
        raise ValueError(f"Invalid YAML in config file: {exc}")

    if not isinstance(config, dict):
        raise ValueError("Config file must contain a YAML mapping (key: value pairs).")

    return config


def validate_config(config: Dict[str, Any]) -> None:
    """Validate required config keys and their types.

    Raises:
        ValueError: on missing keys, wrong types, or invalid values.
    """
    required = {
        "seed": int,
        "window": int,
        "version": str,
    }

    for key, expected_type in required.items():
        if key not in config:
            raise ValueError(f"Config missing required key: '{key}'")
        if not isinstance(config[key], expected_type):
            raise ValueError(
                f"Config key '{key}' must be {expected_type.__name__}, "
                f"got {type(config[key]).__name__}."
            )

    if config["window"] <= 0:
        raise ValueError("Config key 'window' must be a positive integer.")


# ---------------------------------------------------------------------------
# Data loading & validation
# ---------------------------------------------------------------------------

def load_data(input_path: str) -> pd.DataFrame:
    """Load CSV dataset from *input_path* and validate it.

    Raises:
        FileNotFoundError: if the file does not exist.
        ValueError: for empty files, parse errors, missing/invalid columns.
    """
    try:
        df = pd.read_csv(input_path)
    except FileNotFoundError:
        raise FileNotFoundError(f"Input data file not found: {input_path}")
    except pd.errors.EmptyDataError:
        raise ValueError(f"Input data file is empty: {input_path}")
    except pd.errors.ParserError as exc:
        raise ValueError(f"CSV parse error in '{input_path}': {exc}")

    if df.empty:
        raise ValueError("Dataset is empty (zero rows after parsing).")

    if "close" not in df.columns:
        raise ValueError(
            f"Dataset missing required column 'close'. "
            f"Found columns: {list(df.columns)}"
        )

    if not np.issubdtype(df["close"].dtype, np.number):
        raise ValueError(
            f"Column 'close' must be numeric, got dtype '{df['close'].dtype}'."
        )

    return df


# ---------------------------------------------------------------------------
# Feature engineering
# ---------------------------------------------------------------------------

def compute_features(df: pd.DataFrame, window: int) -> pd.DataFrame:
    """Add 'rolling_mean' column using a rolling window on 'close'.

    The first (window-1) rows will have NaN rolling mean — this is expected
    and those rows are excluded from metric calculation downstream.

    Args:
        df: DataFrame containing a 'close' column.
        window: Rolling window size.

    Raises:
        ValueError: if window is larger than the dataset.
    """
    if window > len(df):
        raise ValueError(
            f"Window size ({window}) is larger than the dataset length ({len(df)}). "
            "Cannot compute rolling mean."
        )

    df = df.copy()
    df["rolling_mean"] = df["close"].rolling(window=window).mean()
    return df


# ---------------------------------------------------------------------------
# Signal generation
# ---------------------------------------------------------------------------

def generate_signals(df: pd.DataFrame) -> pd.DataFrame:
    """Add 'signal' column: 1 if close > rolling_mean, else 0.

    Rows where rolling_mean is NaN keep NaN signals and are excluded from
    metric calculation — this preserves determinism.
    """
    df = df.copy()
    # Use NaN-safe comparison: NaN rolling_mean → NaN signal
    df["signal"] = np.where(
        df["rolling_mean"].isna(),
        np.nan,
        (df["close"] > df["rolling_mean"]).astype(float),
    )
    return df


# ---------------------------------------------------------------------------
# Metrics computation
# ---------------------------------------------------------------------------

def compute_metrics(
    df: pd.DataFrame,
    version: str,
    seed: int,
    start_time: float,
) -> Dict[str, Any]:
    """Compute and return the success metrics dictionary.

    NaN rows (first window-1 rows) are excluded from signal_rate.

    Args:
        df: DataFrame with 'signal' column.
        version: Pipeline version string from config.
        seed: Random seed used for reproducibility.
        start_time: Unix timestamp from time.time() at job start.

    Returns:
        Dict matching the required metrics.json success schema.
    """
    valid_df = df.dropna(subset=["rolling_mean"])
    signal_rate = round(float(valid_df["signal"].mean()), 4)
    latency_ms = int((time.time() - start_time) * 1000)

    return {
        "version": version,
        "rows_processed": int(len(df)),
        "metric": "signal_rate",
        "value": signal_rate,
        "latency_ms": latency_ms,
        "seed": seed,
        "status": "success",
    }


# ---------------------------------------------------------------------------
# Output writer
# ---------------------------------------------------------------------------

def write_metrics(metrics: Dict[str, Any], output_path: str) -> None:
    """Write *metrics* dict as formatted JSON to *output_path*.

    This function is always called — even on failure — so metrics.json is
    guaranteed to exist after every run.
    """
    with open(output_path, "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2)


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def main() -> None:
    """Main pipeline entry point wired via argparse CLI."""
    parser = argparse.ArgumentParser(
        description="MLOps trading signal batch pipeline."
    )
    parser.add_argument("--input",    required=True, help="Path to input CSV file")
    parser.add_argument("--config",   required=True, help="Path to YAML config file")
    parser.add_argument("--output",   required=True, help="Path for output metrics.json")
    parser.add_argument("--log-file", required=True, dest="log_file",
                        help="Path for output run.log")
    args = parser.parse_args()

    # ---- Logging must be set up first so all errors are captured ----------
    logger = setup_logging(args.log_file)

    start_time = time.time()
    # version is not yet known; use placeholder for error schema
    version_fallback = "unknown"

    try:
        # ------------------------------------------------------------------
        # Step 0 — Job start
        # ------------------------------------------------------------------
        logger.info("Job started")
        logger.info(
            "Arguments: input=%s, config=%s, output=%s, log_file=%s",
            args.input, args.config, args.output, args.log_file,
        )

        # ------------------------------------------------------------------
        # Step 1 — Load & validate config
        # ------------------------------------------------------------------
        logger.info("Loading config from: %s", args.config)
        config = load_config(args.config)
        validate_config(config)

        seed: int    = config["seed"]
        window: int  = config["window"]
        version: str = config["version"]
        version_fallback = version

        logger.info(
            "Config loaded: seed=%d, window=%d, version=%s",
            seed, window, version,
        )

        # Set global reproducibility seed
        np.random.seed(seed)
        logger.info("NumPy random seed set to %d", seed)

        # ------------------------------------------------------------------
        # Step 2 — Load & validate dataset
        # ------------------------------------------------------------------
        logger.info("Loading dataset from: %s", args.input)
        df = load_data(args.input)
        logger.info("Rows loaded: %d", len(df))

        # ------------------------------------------------------------------
        # Step 3 — Compute rolling mean
        # ------------------------------------------------------------------
        logger.info("Computing rolling mean (window=%d)", window)
        df = compute_features(df, window)
        nan_rows = int(df["rolling_mean"].isna().sum())
        logger.info(
            "Rolling mean computed. NaN rows (first window-1): %d", nan_rows
        )

        # ------------------------------------------------------------------
        # Step 4 — Generate signals
        # ------------------------------------------------------------------
        logger.info("Generating signals (close > rolling_mean → 1, else 0)")
        df = generate_signals(df)
        valid_count = int(df["signal"].notna().sum())
        logger.info(
            "Signals generated. Valid signal rows: %d / %d",
            valid_count, len(df),
        )

        # ------------------------------------------------------------------
        # Step 5 — Compute metrics
        # ------------------------------------------------------------------
        logger.info("Computing metrics")
        metrics = compute_metrics(df, version, seed, start_time)
        logger.info(
            "Metrics: rows_processed=%d, signal_rate=%s, latency_ms=%d",
            metrics["rows_processed"],
            metrics["value"],
            metrics["latency_ms"],
        )

        # ------------------------------------------------------------------
        # Step 6 — Write metrics (SUCCESS)
        # ------------------------------------------------------------------
        write_metrics(metrics, args.output)
        logger.info("Metrics written to: %s", args.output)
        logger.info("Job completed successfully")

        # Print to stdout for Docker visibility
        print(json.dumps(metrics, indent=2))
        sys.exit(0)

    except Exception as exc:  # noqa: BLE001
        error_message = str(exc)
        logger.error("Job failed: %s", error_message)
        logger.error("Full traceback:\n%s", traceback.format_exc())

        error_metrics: Dict[str, Any] = {
            "version": version_fallback,
            "status": "error",
            "error_message": error_message,
        }

        # Always write metrics.json — even on failure
        try:
            write_metrics(error_metrics, args.output)
            logger.info("Error metrics written to: %s", args.output)
        except Exception as write_exc:  # noqa: BLE001
            logger.error("Failed to write error metrics: %s", write_exc)

        print(json.dumps(error_metrics, indent=2))
        sys.exit(1)


if __name__ == "__main__":
    main()
