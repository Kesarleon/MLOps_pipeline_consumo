import pandas as pd
import logging
import argparse
from src.utils import load_config, setup_logger, check_file_exists

logger = setup_logger(__name__)

def validate_schema(df, required_cols):
    """Checks if all required columns are present."""
    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    logger.info("Schema validation passed.")

def validate_missing_values(df):
    """Checks for missing values in the dataframe."""
    if df.isnull().any().any():
        logger.warning(f"Found missing values:\n{df.isnull().sum()}")
        # Depending on strategy, might raise error or just warn
    else:
        logger.info("No missing values found.")

def validate_negative_sales(df, sales_col='sales'):
    """Checks for negative sales values."""
    if (df[sales_col] < 0).any():
        n_neg = (df[sales_col] < 0).sum()
        logger.warning(f"Found {n_neg} negative sales records.")
    else:
        logger.info("No negative sales found.")

def validate_date_continuity(df, date_col='date', id_col='product_id'):
    """Checks for missing dates for each product."""
    df[date_col] = pd.to_datetime(df[date_col])

    for pid in df[id_col].unique():
        subset = df[df[id_col] == pid].sort_values(date_col)
        min_date = subset[date_col].min()
        max_date = subset[date_col].max()
        expected_range = pd.date_range(start=min_date, end=max_date, freq='D')

        if len(subset) != len(expected_range):
            missing_dates = expected_range.difference(subset[date_col])
            logger.error(f"Product {pid} has missing dates: {missing_dates}")
            raise ValueError(f"Date discontinuity found for product {pid}")

    logger.info("Date continuity check passed.")

def validate_data(config_path='config.yaml'):
    """
    Main function to validate the raw data.
    """
    logger.info("Loading configuration...")
    config = load_config(config_path)

    data_path = config['data']['raw_path']
    logger.info(f"Reading data from {data_path}...")

    if not check_file_exists(data_path):
        logger.error(f"File not found: {data_path}")
        raise FileNotFoundError(f"{data_path} not found")

    try:
        df = pd.read_csv(data_path)
    except Exception as e:
        logger.error(f"Error reading data: {e}")
        raise

    logger.info(f"Data loaded. Shape: {df.shape}")

    # Check Schema
    required_cols = ['date', 'product_id', 'sales']
    validate_schema(df, required_cols)

    # Check Missing Values
    validate_missing_values(df)

    # Check Negative Sales
    validate_negative_sales(df)

    # Check Date Continuity
    validate_date_continuity(df)

    logger.info("Data validation completed successfully.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Validate retail sales data.")
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to config file.")
    args = parser.parse_args()

    validate_data(args.config)
