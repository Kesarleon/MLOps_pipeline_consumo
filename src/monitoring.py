import numpy as np
import pandas as pd
import logging
from src.utils import setup_logger

logger = setup_logger(__name__)

def calculate_psi(expected, actual, buckets=10):
    """
    Calculate the PSI (Population Stability Index) for a single variable.
    Args:
       expected (array-like): Reference distribution (training data).
       actual (array-like): Current distribution (production data).
       buckets (int): Number of quantiles.
    Returns:
       psi_value (float): PSI value.
    """
    expected = np.array(expected)
    actual = np.array(actual)

    # Define breakpoints based on expected distribution
    try:
        breakpoints = np.percentile(expected, np.linspace(0, 100, buckets + 1))
    except IndexError:
        logger.warning("Not enough data for PSI calculation.")
        return 0.0

    # Handle edge cases by extending range to infinity
    breakpoints[0] = -np.inf
    breakpoints[-1] = np.inf

    # Calculate frequencies
    expected_counts, _ = np.histogram(expected, breakpoints)
    actual_counts, _ = np.histogram(actual, breakpoints)

    # Calculate proportions
    expected_percents = expected_counts / len(expected)
    actual_percents = actual_counts / len(actual)

    # Avoid division by zero
    expected_percents = np.where(expected_percents == 0, 0.0001, expected_percents)
    actual_percents = np.where(actual_percents == 0, 0.0001, actual_percents)

    # Calculate PSI
    psi_values = (expected_percents - actual_percents) * np.log(expected_percents / actual_percents)
    psi = np.sum(psi_values)

    return psi

def monitor_drift(reference_df, current_df, ref_col='sales', curr_col='predicted_sales'):
    """
    Checks for drift between reference and current data.
    """
    logger.info("Calculating PSI...")

    # Ensure no NaNs
    ref_data = reference_df[ref_col].dropna()
    curr_data = current_df[curr_col].dropna()

    if len(curr_data) == 0:
        logger.error("Current data is empty. Cannot calculate PSI.")
        return 0.0, "Error"

    psi = calculate_psi(ref_data, curr_data, buckets=10)

    logger.info(f"PSI Value: {psi:.4f}")

    status = "Stable"
    if psi > 0.2:
        status = "Severe Drift"
        logger.error(f"Drift Detected! PSI: {psi:.4f}")
    elif psi > 0.1:
        status = "Moderate Drift"
        logger.warning(f"Moderate Drift. PSI: {psi:.4f}")
    else:
        logger.info("No significant drift detected.")

    return psi, status
