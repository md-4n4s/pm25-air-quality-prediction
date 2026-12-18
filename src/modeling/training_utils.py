from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.pipeline import Pipeline

from src.modeling.experiment_tracker import save_experiment

SKEWED_FEATURES = [
    "pm25",
    "pm25_lag_1h",
    "pm25_lag_2h",
    "pm25_lag_3h",
    "pm25_lag_6h",
    "pm25_lag_12h",
    "pm25_lag_24h",
    "pm25_roll_mean_3h",
    "pm25_roll_mean_6h",
    "pm25_roll_mean_12h",
    "pm25_roll_mean_24h",
    "pm25_roll_std_24h",
    "pm25_roll_max_24h",
    "pm25_roll_min_24h",
    "dewpoint",
    "precipitation",
    "boundary_layer_height",
    "wind_speed",
]

SCALING_FEATURES = [
    "pm25",
    "pm25_lag_1h",
    "pm25_lag_2h",
    "pm25_lag_3h",
    "pm25_lag_6h",
    "pm25_lag_12h",
    "pm25_lag_24h",
    "pm25_roll_mean_3h",
    "pm25_roll_mean_6h",
    "pm25_roll_mean_12h",
    "pm25_roll_mean_24h",
    "pm25_roll_std_24h",
    "pm25_roll_max_24h",
    "pm25_roll_min_24h",
    "temperature",
    "dewpoint",
    "wind_u",
    "wind_v",
    "precipitation",
    "boundary_layer_height",
    "relative_humidity",
    "wind_speed",
]


def load_data(
    train_path: Path, test_path: Path, removed_features: list[str]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load training and testing datasets and remove specified features.

    Parameters
    ----------
    train_path : Path
        Path to the training dataset CSV file.
    test_path : Path
        Path to the testing dataset CSV file.
    removed_features : list[str]
        Names of columns to remove from both datasets.

    Returns
    -------
    Tuple[pd.DataFrame, pd.DataFrame]
        The processed training and testing DataFrames.
    """
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    train_df = train_df.drop(columns=removed_features)
    test_df = test_df.drop(columns=removed_features)

    return train_df, test_df


def prepare_features(
    train_df: pd.DataFrame, test_df: pd.DataFrame, target: str
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Separate features and target variables and validate the datasets.

    Extracts the target variable from the training and testing DataFrames,
    then checks that both datasets have matching feature columns and
    contain no missing values.

    Parameters
    ----------
    train_df : pd.DataFrame
        Training dataset containing features and the target variable.
    test_df : pd.DataFrame
        Testing dataset containing features and the target variable.
    target : str
        Name of the target column to predict.

    Returns
    -------
    Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]
        X_train : pd.DataFrame
            Training features.
        X_test : pd.DataFrame
            Testing features.
        y_train : pd.Series
            Training target values.
        y_test : pd.Series
            Testing target values.

    Raises
    ------
    KeyError
        If the target column is missing from either dataset.
    ValueError
        If training and testing feature columns do not match or
        if missing values are detected in features or targets.
    """
    X_train = train_df.drop(columns=[target])
    y_train = train_df[target]

    X_test = test_df.drop(columns=[target])
    y_test = test_df[target]

    if list(X_train.columns) != list(X_test.columns):
        raise ValueError("Training and testing features do not match.")

    if X_train.isna().any().any() or X_test.isna().any().any():
        raise ValueError("Missing values detected in the feature data.")

    if y_train.isna().any() or y_test.isna().any():
        raise ValueError("Missing values detected in the target.")

    return X_train, X_test, y_train, y_test


def create_model(preprocessor: Any, model: Any) -> Pipeline:
    """
    Create a machine learning pipeline combining preprocessing and a model.

    Parameters
    ----------
    preprocessor : Any
        Scikit-learn transformer or ColumnTransformer used to preprocess
        the input features.
    model : Any
        Scikit-learn estimator used for prediction.

    Returns
    -------
    Pipeline
        A scikit-learn Pipeline containing the preprocessor followed
        by the model.
    """
    model = Pipeline(
        [
            ("Preprocessor", preprocessor),
            ("Model", model),
        ]
    )

    return model


def evaluate_model(
    model: Pipeline, X_test: pd.DataFrame, y_test: pd.Series
) -> dict[str, float]:
    """
    Evaluate a trained regression model using standard performance metrics.

    Generates predictions for the test features and calculates the
    coefficient of determination (R2), mean absolute error (MAE),
    and root mean squared error (RMSE).

    Parameters
    ----------
    model : Pipeline
        Trained scikit-learn pipeline used to generate predictions.
    X_test : pd.DataFrame
        Test features.
    y_test : pd.Series
        Actual target values corresponding to the test features.

    Returns
    -------
    dict[str, float]
        Dictionary containing the R2, MAE, and RMSE scores,
        rounded to four decimal places.
    """
    y_pred = model.predict(X_test)

    return {
        "R2": round(r2_score(y_test, y_pred), 4),
        "MAE": round(mean_absolute_error(y_test, y_pred), 4),
        "RMSE": round(root_mean_squared_error(y_test, y_pred), 4),
    }


def create_preprocessor(transformer: Any, scaler: Any, removed_features: list[str]) -> ColumnTransformer:
    """
    Create a preprocessing pipeline for feature transformation and scaling.

    Applies the specified transformer to skewed features and the scaler
    to scaling features. Features not explicitly specified are passed
    through unchanged.

    Parameters
    ----------
    transformer : Any
        Scikit-learn transformer applied to SKEWED_FEATURES.
    scaler : Any
        Scikit-learn scaler applied to SCALING_FEATURES.
    removed_features : list[str]
        List of features removed.

    Returns
    -------
    ColumnTransformer
        Configured feature preprocessing transformer.
    """
    skewed_features = [feature for feature in SKEWED_FEATURES if feature not in removed_features]
    scaling_features = [feature for feature in SCALING_FEATURES if feature not in removed_features]

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "power_and_scale",
                transformer,
                skewed_features,
            ),
            ("scale_only", scaler, scaling_features),
        ],
        remainder="passthrough",
    )

    return preprocessor


def main_pipeline(
    removed_features,
    model,
    model_name,
    transformer,
    scaler,
    predict_1h=True,
    scaling_name="StandardScaler",
    transformation_name="Yeo-Johnson",
):
    """
    Execute the complete training and evaluation workflow.

    Loads the appropriate training and testing datasets, prepares the
    features and target variables, constructs a preprocessing and
    modeling pipeline, trains the model, evaluates its
    performance, and saves the experiment results.

    Parameters
    ----------
    removed_features : list[str]
        Names of columns to remove from the datasets.
    model : Any
        Scikit-learn estimator to train.
    model_name : str
        Name of the model for experiment tracking.
    transformer : Any
        Feature transformer used for skewed features.
    scaler : Any
        Feature scaler used for scaling features.
    predict_1h : bool, default=True
        Whether to train for 1-hour-ahead prediction.
        If False, trains for 24-hour-ahead prediction.
    scaling_name : str, default="StandardScaler"
        Name of the scaling technique recorded in experiment results.
    transformation_name : str, default="Yeo-Johnson"
        Name of the transformation technique recorded in experiment results.

    Returns
    -------
    dict[str, Any]
        Experiment details containing the model name, number of features,
        evaluation metrics, and preprocessing configuration when applicable.
    """
    if predict_1h:
        train_path = Path(
            "../../../data/processed/predict_1h_data/encoded/train_data.csv"
        )
        test_path = Path(
            "../../../data/processed/predict_1h_data/encoded/test_data.csv"
        )
    else:
        train_path = Path(
            "../../../data/processed/predict_24h_data/encoded/train_data.csv"
        )
        test_path = Path(
            "../../../data/processed/predict_24h_data/encoded/test_data.csv"
        )

    target = "pm25_target_1h" if predict_1h else "pm25_target_24h"

    train_df, test_df = load_data(train_path, test_path, removed_features)

    X_train, X_test, y_train, y_test = prepare_features(
        train_df,
        test_df,
        target,
    )

    preprocessor = create_preprocessor(transformer, scaler, removed_features)

    model = create_model(preprocessor, model)

    model.fit(X_train, y_train)

    metrics = evaluate_model(model, X_test, y_test)

    results = {
        "model": model_name,
        "num_of_features": len(X_train.columns),
        "scaling": scaling_name,
        "transformation": transformation_name,
        **metrics,
    }

    save_experiment(results, "experiments/results.csv")
