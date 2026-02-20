import pandas as pd
import numpy as np
import logging
import argparse
import os
from src.utils import load_config, setup_logger

logger = setup_logger(__name__)

def generate_product_series(start_date, end_date, product_id, seed=42, trend_slope=0.001, anomaly_fraction=0.01):
    """
    Generates a synthetic time series for a single product with trend, seasonality, and noise.

    Args:
        start_date (str): Start date (YYYY-MM-DD).
        end_date (str): End date (YYYY-MM-DD).
        product_id (int): Product identifier.
        seed (int): Random seed for reproducibility.
        trend_slope (float): Linear trend slope.
        anomaly_fraction (float): Fraction of data points to be anomalies.

    Returns:
        pd.DataFrame: DataFrame with 'date', 'product_id', and 'sales'.
    """
    np.random.seed(seed + product_id)  # Different seed per product
    dates = pd.date_range(start=start_date, end=end_date, freq='D')
    n = len(dates)
    t = np.arange(n)

    # Base level (different for each product)
    base_level = np.random.uniform(50, 150)

    # Trend
    trend = base_level + (trend_slope * t)

    # Weekly Seasonality (7 day cycle)
    # Using sine waves. 2*pi*t/7 gives a period of 7
    weekly_seasonality = 10 * np.sin(2 * np.pi * t / 7)

    # Yearly Seasonality (365.25 day cycle)
    yearly_seasonality = 20 * np.sin(2 * np.pi * t / 365.25)

    # Noise
    noise = np.random.normal(0, 5, n)

    # Combine components
    sales = trend + weekly_seasonality + yearly_seasonality + noise

    # Add Anomalies
    n_anomalies = int(n * anomaly_fraction)
    anomaly_indices = np.random.choice(n, n_anomalies, replace=False)
    # Introduce large spikes or drops
    sales[anomaly_indices] += np.random.choice([-1, 1], n_anomalies) * np.random.uniform(20, 50, n_anomalies)

    # Ensure sales are non-negative
    sales = np.maximum(sales, 0)

    df = pd.DataFrame({
        'date': dates,
        'product_id': product_id,
        'sales': sales
    })

    return df

def simulate_data(config_path='config.yaml'):
    """
    Simulates retail sales data based on configuration.

    Args:
        config_path (str): Path to configuration file.
    """
    logger.info("Loading configuration...")
    config = load_config(config_path)

    sim_config = config['data']['simulation']
    start_date = sim_config['start_date']
    end_date = sim_config['end_date']
    n_products = sim_config['n_products']
    seed = sim_config.get('seed', 42)
    trend_slope = sim_config.get('trend_slope', 0.001)
    anomaly_fraction = sim_config.get('anomaly_fraction', 0.01)

    output_path = config['data']['raw_path']

    logger.info(f"Generating data for {n_products} products from {start_date} to {end_date}...")

    all_data = []
    for pid in range(1, n_products + 1):
        df_prod = generate_product_series(
            start_date, end_date, pid,
            seed=seed,
            trend_slope=trend_slope,
            anomaly_fraction=anomaly_fraction
        )
        all_data.append(df_prod)

    final_df = pd.concat(all_data, ignore_index=True)

    # Save to CSV
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    final_df.to_csv(output_path, index=False)
    logger.info(f"Data saved to {output_path}. Shape: {final_df.shape}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Simulate retail sales data.")
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to config file.")
    args = parser.parse_args()

    simulate_data(args.config)
