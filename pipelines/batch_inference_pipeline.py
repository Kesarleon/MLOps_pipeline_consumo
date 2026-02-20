import argparse
import sys
import os
import pandas as pd

# Ensure src is in path
sys.path.append(os.getcwd())

from src.predict import predict_batch
from src.monitoring import monitor_drift
from src.utils import setup_logger, load_config

logger = setup_logger(__name__)

def run_inference_pipeline(config_path='config.yaml'):
    logger.info("Starting Batch Inference Pipeline...")

    # Step 1: Generate Predictions
    logger.info("Step 1: Generating Predictions")
    try:
        predictions_df = predict_batch(config_path)
    except Exception as e:
        logger.error(f"Prediction failed: {e}")
        sys.exit(1)

    # Step 2: Monitoring
    logger.info("Step 2: Monitoring & Drift Detection")
    config = load_config(config_path)
    raw_path = config['data']['raw_path']

    if os.path.exists(raw_path):
        reference_df = pd.read_csv(raw_path)

        # We compare distribution of predicted sales vs historical sales
        # This is a simple drift check.
        # Ideally we compare recent history vs forecast.

        # Use last 90 days of history as reference
        reference_df['date'] = pd.to_datetime(reference_df['date'])
        cutoff_date = reference_df['date'].max() - pd.Timedelta(days=90)
        recent_history = reference_df[reference_df['date'] > cutoff_date]

        psi, status = monitor_drift(
            recent_history,
            predictions_df,
            ref_col='sales',
            curr_col='predicted_sales'
        )

        logger.info(f"Monitoring Status: {status}")
    else:
        logger.warning("Reference data not found. Skipping monitoring.")

    logger.info("Inference Pipeline completed successfully.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run batch inference pipeline.")
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to config file.")
    args = parser.parse_args()

    run_inference_pipeline(args.config)
