import pytest
import pandas as pd
import numpy as np
from src.feature_engineering import FeatureEngineer
from src.utils import load_config

def test_feature_engineering_lags():
    # Mock config
    config = {
        'feature_engineering': {
            'target_col': 'sales',
            'date_col': 'date',
            'id_cols': ['product_id'],
            'lags': [1],
            'rolling_windows': [2],
            'categorical_cols': ['product_id']
        }
    }

    fe = FeatureEngineer(config)

    # Create simple data
    dates = pd.date_range(start='2021-01-01', periods=5, freq='D')
    df = pd.DataFrame({
        'date': dates,
        'product_id': 1,
        'sales': [10, 20, 30, 40, 50]
    })

    processed_df = fe.run(df, drop_na=False)

    # Check date features
    assert 'day_of_week' in processed_df.columns
    assert 'month' in processed_df.columns

    # Check Lags
    assert 'lag_1' in processed_df.columns
    # First row lag_1 should be NaN
    assert np.isnan(processed_df.iloc[0]['lag_1'])
    # Second row lag_1 should be 10 (sales of day 1)
    assert processed_df.iloc[1]['lag_1'] == 10.0

    # Check Rolling
    # rolling_mean_2.
    # Shift 1 then roll 2.
    # Row 0: shift(1) -> NaN. Roll -> NaN.
    # Row 1: shift(1) -> 10. Roll(2) -> NaN (need 2 values).
    # Row 2: shift(1) -> 20. Prev shift(1) was 10. Window [10, 20]. Mean 15.

    assert 'rolling_mean_2' in processed_df.columns
    # Row 2 (index 2) should have rolling mean of 10 and 20 -> 15
    assert processed_df.iloc[2]['rolling_mean_2'] == 15.0

def test_feature_engineering_multiple_products():
    config = {
        'feature_engineering': {
            'target_col': 'sales',
            'date_col': 'date',
            'id_cols': ['product_id'],
            'lags': [1],
            'rolling_windows': [2],
            'categorical_cols': ['product_id']
        }
    }

    fe = FeatureEngineer(config)

    dates = pd.date_range(start='2021-01-01', periods=3, freq='D')
    df_p1 = pd.DataFrame({'date': dates, 'product_id': 1, 'sales': [10, 20, 30]})
    df_p2 = pd.DataFrame({'date': dates, 'product_id': 2, 'sales': [100, 200, 300]})
    df = pd.concat([df_p1, df_p2]).reset_index(drop=True)

    processed_df = fe.run(df, drop_na=False)

    # Check lag for product 2
    # Ensure no leakage from product 1
    # Product 2 starts at index 3
    # Lag 1 for index 3 should be NaN (start of group)

    p2_start_idx = 3
    assert np.isnan(processed_df.iloc[p2_start_idx]['lag_1'])
    assert processed_df.iloc[p2_start_idx + 1]['lag_1'] == 100.0
