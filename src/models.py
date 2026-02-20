import pandas as pd
import numpy as np
from abc import ABC, abstractmethod
from prophet import Prophet
import xgboost as xgb
import logging

logger = logging.getLogger(__name__)

class BaseModel(ABC):
    @abstractmethod
    def fit(self, X, y):
        pass

    @abstractmethod
    def predict(self, X):
        pass

class NaiveModel(BaseModel):
    """
    Baseline model that predicts the value from 7 days ago (weekly seasonality).
    If not available, falls back to mean.
    """
    def __init__(self, lag=7):
        self.lag = lag
        self.global_mean = 0

    def fit(self, X, y):
        self.global_mean = y.mean()
        # Naive model doesn't really 'train' parameters, but we might store statistics.
        return self

    def predict(self, X):
        """
        Predicts using the value from 'lag' days ago.
        Expects X to have a 'lag_{self.lag}' column.
        """
        lag_col = f'lag_{self.lag}'
        if lag_col in X.columns:
            return X[lag_col].fillna(self.global_mean).values
        else:
            logger.warning(f"{lag_col} not found in features. Predicting global mean.")
            return np.full(len(X), self.global_mean)

class ProphetWrapper(BaseModel):
    """
    Wrapper for Facebook Prophet.
    Trains a separate model for each product_id.
    """
    def __init__(self, **params):
        self.params = params
        self.models = {}

    def fit(self, X, y):
        """
        Fits a Prophet model for each product_id in X.
        """
        df = X.copy()
        # Ensure date is datetime
        if 'date' in df.columns:
            df['date'] = pd.to_datetime(df['date'])

        df['y'] = y.values

        unique_products = df['product_id'].unique()
        for pid in unique_products:
            # Filter data for this product
            df_prod = df[df['product_id'] == pid].copy()

            # Prepare for Prophet: ds, y
            # Assumes 'date' column exists in X
            df_prophet = df_prod[['date', 'y']].rename(columns={'date': 'ds'})

            model = Prophet(**self.params)

            # Add regressors if present in X (excluding date, product_id, y)
            # For simplicity in this demo, we stick to univariate + seasonality
            # But we could add extra regressors here.

            model.fit(df_prophet)
            self.models[pid] = model

        return self

    def predict(self, X):
        """
        Predicts using the appropriate model for each product_id.
        """
        df = X.copy()
        # Ensure date is datetime
        if 'date' in df.columns:
            df['date'] = pd.to_datetime(df['date'])

        predictions = pd.Series(index=df.index, dtype=float)

        unique_products = df['product_id'].unique()

        for pid in unique_products:
            if pid not in self.models:
                logger.warning(f"No model found for product {pid}. Returning NaNs.")
                continue

            model = self.models[pid]
            df_prod = df[df['product_id'] == pid].copy()
            df_prophet = df_prod[['date']].rename(columns={'date': 'ds'})

            forecast = model.predict(df_prophet)

            # Align predictions with original index
            predictions.loc[df_prod.index] = forecast['yhat'].values

        return predictions.values

class XGBoostWrapper(BaseModel):
    """
    Wrapper for XGBoost Regressor.
    """
    def __init__(self, **params):
        self.model = xgb.XGBRegressor(**params)
        self.feature_names = None

    def fit(self, X, y):
        # Drop non-numeric columns usually not handled by XGBoost natively without encoding
        # We assume X has already been processed (dates as features, product_id as int)

        # Exclude 'date' column as it's datetime object usually
        X_train = X.drop(columns=['date'], errors='ignore')

        self.feature_names = X_train.columns.tolist()
        self.model.fit(X_train, y)
        return self

    def predict(self, X):
        X_test = X.drop(columns=['date'], errors='ignore')
        # Ensure columns are in same order
        X_test = X_test[self.feature_names]
        return self.model.predict(X_test)
