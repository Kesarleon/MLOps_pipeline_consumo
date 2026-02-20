import pandas as pd
import numpy as np
import mlflow
import joblib
import os
import logging
from src.utils import load_config, setup_logger
from src.feature_engineering import FeatureEngineer

logger = setup_logger(__name__)

def load_best_model(experiment_name, config):
    """
    Loads the best model from MLflow based on the 'best_model' tag.
    """
    client = mlflow.tracking.MlflowClient(tracking_uri=config['mlflow']['tracking_uri'])
    experiment = client.get_experiment_by_name(experiment_name)
    if experiment is None:
        raise ValueError(f"Experiment {experiment_name} not found.")

    runs = client.search_runs(
        experiment_ids=[experiment.experiment_id],
        filter_string="tags.best_model = 'true'",
        order_by=["attribute.start_time DESC"],
        max_results=1
    )

    if not runs:
        logger.warning("No run tagged as best_model. Picking the most recent run.")
        runs = client.search_runs(
            experiment_ids=[experiment.experiment_id],
            order_by=["attribute.start_time DESC"],
            max_results=1
        )
        if not runs:
            raise ValueError("No runs found.")

    run = runs[0]
    run_id = run.info.run_id
    model_name = run.data.tags.get('mlflow.runName')

    logger.info(f"Found best run: {run_id} (Model: {model_name})")

    artifacts = client.list_artifacts(run_id)
    # Filter for .pkl files
    pkl_files = [x.path for x in artifacts if x.path.endswith('_model.pkl')]

    if not pkl_files:
        raise ValueError("No model artifact found in the run.")

    model_file = pkl_files[0]
    local_path = client.download_artifacts(run_id, model_file, dst_path='.')

    logger.info(f"Loading model from {local_path}")
    model = joblib.load(local_path)
    os.remove(local_path)

    return model, model_name

def recursive_predict(model, history_df, horizon_days, config):
    """
    Generates predictions recursively for models depending on lagged features.
    """
    fe = FeatureEngineer(config)
    future_predictions = []

    # We need a moving window of history
    # To be safe, we keep enough history for max lag/rolling window
    # Max lag=28, Max rolling=30. Let's keep 60 days.
    current_history = history_df.tail(60).copy()

    product_ids = history_df['product_id'].unique()
    last_date = pd.to_datetime(history_df['date'].max())

    logger.info(f"Starting recursive prediction for {horizon_days} days...")

    for day in range(1, horizon_days + 1):
        next_date = last_date + pd.Timedelta(days=day)

        # 1. Create next day rows (sales = NaN)
        next_rows = []
        for pid in product_ids:
            next_rows.append({
                'date': next_date,
                'product_id': pid,
                'sales': np.nan
            })
        next_df = pd.DataFrame(next_rows)

        # 2. Append to history
        temp_df = pd.concat([current_history, next_df], ignore_index=True)

        # 3. Generate Features
        # FeatureEngineer expects 'date' column to be datetime or string.
        # It converts to datetime internally.
        processed_df = fe.run(temp_df, drop_na=False)

        # 4. Extract the rows for prediction (the ones we just added)
        # They are at the end, or correspond to next_date
        if 'date' in processed_df.columns:
            processed_df['date'] = pd.to_datetime(processed_df['date'])

        target_rows = processed_df[processed_df['date'] == next_date].copy()

        if target_rows.empty:
            logger.error(f"Failed to generate features for {next_date}")
            break

        # 5. Predict
        X_pred = target_rows.drop(columns=['sales'], errors='ignore')

        # Handle XGBoost feature names mismatch if necessary
        # XGBoostWrapper handles it by selecting columns
        preds = model.predict(X_pred)

        # 6. Update sales in target_rows
        target_rows['sales'] = preds

        # 7. Update history with predicted values
        # We need to update the NaN values in temp_df or just append target_rows to a growing history list
        # We update current_history for next iteration

        # Construct the rows to append to history (minimal columns)
        new_history_rows = target_rows[['date', 'product_id', 'sales']]

        current_history = pd.concat([current_history, new_history_rows], ignore_index=True)

        # Limit history size to prevent slowdown
        if len(current_history) > 100:
            current_history = current_history.iloc[-100:]

        future_predictions.append(target_rows)

    return pd.concat(future_predictions, ignore_index=True)

def predict_batch(config_path='config.yaml'):
    config = load_config(config_path)
    mlflow_config = config['mlflow']
    inference_config = config['inference']

    model, model_name = load_best_model(mlflow_config['experiment_name'], config)

    raw_path = config['data']['raw_path']
    df = pd.read_csv(raw_path)
    df['date'] = pd.to_datetime(df['date'])

    horizon = inference_config['horizon_days']

    if model_name == 'prophet':
        # Prophet handles future generation internally via our wrapper or we pass dates
        # Our wrapper expects X with 'date' and 'product_id'
        last_date = df['date'].max()
        future_dates = pd.date_range(start=last_date + pd.Timedelta(days=1), periods=horizon, freq='D')

        future_rows = []
        for pid in df['product_id'].unique():
            for date in future_dates:
                future_rows.append({'date': date, 'product_id': pid})

        X_future = pd.DataFrame(future_rows)
        preds = model.predict(X_future)

        result = X_future.copy()
        result['predicted_sales'] = preds

    elif model_name in ['xgboost', 'naive']:
        logger.info(f"Using recursive prediction for {model_name}...")
        future_df = recursive_predict(model, df, horizon, config)
        result = future_df[['date', 'product_id', 'sales']].rename(columns={'sales': 'predicted_sales'})

    else:
        logger.warning(f"Unknown model type {model_name}. Attempting recursive prediction.")
        future_df = recursive_predict(model, df, horizon, config)
        result = future_df[['date', 'product_id', 'sales']].rename(columns={'sales': 'predicted_sales'})

    output_path = inference_config['output_path']
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    result.to_csv(output_path, index=False)
    logger.info(f"Predictions saved to {output_path}")

    return result

if __name__ == "__main__":
    predict_batch()
