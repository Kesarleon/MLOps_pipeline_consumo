import pandas as pd
import numpy as np
import mlflow
import mlflow.sklearn
import argparse
import joblib
import os
from src.utils import load_config, setup_logger, check_file_exists
from src.model_selection import get_time_series_splits
from src.models import NaiveModel, ProphetWrapper, XGBoostWrapper
from src.evaluate import evaluate_metrics

logger = setup_logger(__name__)

def train_and_evaluate(df, config_path='config.yaml'):
    """
    Trains and evaluates models using cross-validation and MLflow tracking.
    """
    config = load_config(config_path)
    mlflow_config = config['mlflow']
    model_config = config['models']

    mlflow.set_tracking_uri(mlflow_config['tracking_uri'])
    experiment_name = mlflow_config['experiment_name']
    mlflow.set_experiment(experiment_name)

    logger.info(f"Starting experiment: {experiment_name}")

    # Prepare Data
    target_col = config['feature_engineering']['target_col']
    date_col = config['feature_engineering']['date_col']

    # Ensure date is datetime
    df[date_col] = pd.to_datetime(df[date_col])

    # Define models
    models = {}
    if model_config['naive']['enabled']:
        models['naive'] = NaiveModel()

    if model_config['prophet']['enabled']:
        models['prophet'] = ProphetWrapper(**model_config['prophet']['params'])

    if model_config['xgboost']['enabled']:
        models['xgboost'] = XGBoostWrapper(**model_config['xgboost']['params'])

    best_model_name = None
    best_metric_value = float('inf')
    best_run_id = None

    # Metric to optimize
    primary_metric = 'rmse'

    for name, model in models.items():
        with mlflow.start_run(run_name=name):
            logger.info(f"Training {name}...")

            # Log params
            if name == 'prophet':
                mlflow.log_params(model_config['prophet']['params'])
            elif name == 'xgboost':
                mlflow.log_params(model_config['xgboost']['params'])

            # Cross-Validation
            cv_metrics = {'mae': [], 'rmse': [], 'mape': []}

            splits = get_time_series_splits(
                df,
                n_splits=model_config['cv_folds'],
                test_size_days=model_config['test_size_days'],
                gap=model_config['cv_gap'],
                date_col=date_col
            )

            for i, (train_idx, test_idx) in enumerate(splits):
                train_df = df.iloc[train_idx]
                test_df = df.iloc[test_idx]

                X_train = train_df.drop(columns=[target_col])
                y_train = train_df[target_col]
                X_test = test_df.drop(columns=[target_col])
                y_test = test_df[target_col]

                model.fit(X_train, y_train)
                preds = model.predict(X_test)

                metrics = evaluate_metrics(y_test, preds)

                for k, v in metrics.items():
                    cv_metrics[k].append(v)

            # Log average metrics
            for k, v in cv_metrics.items():
                mean_val = np.mean(v)
                mlflow.log_metric(f"cv_{k}", mean_val)
                logger.info(f"{name} CV {k}: {mean_val:.4f}")

            # Train on full dataset
            X = df.drop(columns=[target_col])
            y = df[target_col]
            model.fit(X, y)

            # Save model
            # For simplicity, we use joblib and log as artifact
            model_path = f"{name}_model.pkl"
            joblib.dump(model, model_path)
            mlflow.log_artifact(model_path)
            os.remove(model_path)

            # Check if best
            current_metric = np.mean(cv_metrics[primary_metric])
            if current_metric < best_metric_value:
                best_metric_value = current_metric
                best_model_name = name
                best_run_id = mlflow.active_run().info.run_id

    logger.info(f"Best model: {best_model_name} with {primary_metric}: {best_metric_value:.4f}")

    # Register Best Model (or tag it)
    if best_run_id:
        client = mlflow.tracking.MlflowClient()
        client.set_tag(best_run_id, "best_model", "true")
        logger.info(f"Tagged run {best_run_id} as best model.")

        # In a real scenario, we would register to Model Registry here
        # mlflow.register_model(f"runs:/{best_run_id}/model", "RetailForecastingModel")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train forecasting models.")
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to config file.")
    args = parser.parse_args()

    # Load processed data
    config = load_config(args.config)
    processed_path = config['data']['processed_path']

    if not check_file_exists(processed_path):
        logger.error(f"Processed data not found at {processed_path}. Run feature engineering first.")
        exit(1)

    df = pd.read_csv(processed_path)
    train_and_evaluate(df, args.config)
