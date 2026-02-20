import pandas as pd
from sklearn.model_selection import TimeSeriesSplit

def get_time_series_splits(df, n_splits=3, test_size_days=30, gap=0, date_col='date'):
    """
    Generates train/test indices for time series cross validation.

    Args:
        df (pd.DataFrame): Dataframe containing the data.
        n_splits (int): Number of folds.
        test_size_days (int): Size of the test set in days (approx, based on index if daily).
        gap (int): Gap between train and test.
        date_col (str): Name of the date column.

    Yields:
        (train_index, test_index)
    """
    # Assuming daily data and sorted by date
    df = df.sort_values(by=date_col)
    unique_dates = df[date_col].unique()
    n_samples = len(unique_dates)

    # We want fixed test size, so TimeSeriesSplit might need adjustment or we do custom rolling.
    # sklearn TimeSeriesSplit increases training set size.
    # Rolling window usually means fixed training size too, but expanding window is also common.
    # We'll stick to expanding window (train on past, predict next) which TimeSeriesSplit does.

    # However, sklearn's TimeSeriesSplit doesn't strictly enforce "30 days test".
    # It splits the data into n_splits + 1 chunks.

    # Let's implement a custom generator for better control over test size.

    for i in range(n_splits):
        # We work backwards from the end
        test_end_idx = n_samples - 1 - (i * test_size_days)
        test_start_idx = test_end_idx - test_size_days + 1

        if test_start_idx < 0:
            break

        test_dates = unique_dates[test_start_idx : test_end_idx + 1]

        # Train is everything before test_start_idx - gap
        train_end_idx = test_start_idx - 1 - gap

        if train_end_idx < 0:
            break

        train_dates = unique_dates[:train_end_idx + 1]

        train_mask = df[date_col].isin(train_dates)
        test_mask = df[date_col].isin(test_dates)

        train_index = df[train_mask].index
        test_index = df[test_mask].index

        yield train_index, test_index
