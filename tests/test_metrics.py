import pytest
import pandas as pd
import numpy as np
import os
from src.evaluate import evaluate_metrics
from src.monitoring import calculate_psi

def test_evaluate_metrics():
    y_true = [100, 200, 300]
    y_pred = [110, 190, 300]

    metrics = evaluate_metrics(y_true, y_pred)

    assert 'mae' in metrics
    assert 'rmse' in metrics
    assert 'mape' in metrics

    assert metrics['mae'] == (10 + 10 + 0) / 3
    assert metrics['mape'] > 0

def test_calculate_psi_no_drift():
    # Same distribution
    expected = np.random.normal(0, 1, 1000)
    actual = np.random.normal(0, 1, 1000)

    psi = calculate_psi(expected, actual)
    assert psi < 0.1 # Should be stable

def test_calculate_psi_drift():
    # Different distribution
    expected = np.random.normal(0, 1, 1000)
    actual = np.random.normal(2, 1, 1000)

    psi = calculate_psi(expected, actual)
    assert psi > 0.2 # Should be drift
