import argparse
import sys
import os

# Ensure src is in path
sys.path.append(os.getcwd())

from src.simulate_data import simulate_data
from src.data_validation import validate_data
from src.feature_engineering import run_feature_engineering
from src.train import train_and_evaluate
from src.utils import setup_logger, load_config, check_file_exists
import pandas as pd

logger = setup_logger(__name__)

def run_pipeline(config_path='config.yaml'):
    logger.info("Starting Training Pipeline...")

    # Step 1: Simulate Data
    logger.info("Step 1: Simulating Data")
    simulate_data(config_path)

    # Step 1.5: Validate Data
    logger.info("Step 1.5: Validating Data")
    try:
        validate_data(config_path)
    except Exception as e:
        logger.error(f"Data validation failed: {e}")
        sys.exit(1)

    # Step 2: Feature Engineering
    logger.info("Step 2: Feature Engineering")
    run_feature_engineering(config_path)

    # Step 3: Train & Evaluate
    logger.info("Step 3: Model Training & Evaluation")

    # Load config to get processed path
    config = load_config(config_path)
    processed_path = config['data']['processed_path']

    if check_file_exists(processed_path):
        df = pd.read_csv(processed_path)
        train_and_evaluate(df, config_path)
    else:
        logger.error("Processed data missing!")
        sys.exit(1)

    logger.info("Pipeline completed successfully.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run full training pipeline.")
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to config file.")
    args = parser.parse_args()

    run_pipeline(args.config)
