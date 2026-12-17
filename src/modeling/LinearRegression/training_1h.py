from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PowerTransformer, StandardScaler

from src.modeling.experiment_tracker import save_experiment
from src.modeling.training_utils import (
    SCALING_FEATURES,
    SKEWED_FEATURES,
    create_model,
    evaluate_model,
    load_data,
    prepare_features,
)

TRAIN_PATH = Path("../../../data/processed/predict_1h_data/encoded/train_data.csv")

TEST_PATH = Path("../../../data/processed/predict_1h_data/encoded/test_data.csv")

TARGET = "pm25_target_1h"

REMOVED_FEATURES = [
    "Unnamed: 0",
    "precipitation",
    "weekend_indicator",
    "pm25_lag_24h",
    "city_Islamabad/Rawalpindi",
    "city_Karachi",
    "city_Lahore",
    "city_Peshawar",
    "city_Quetta",
]

MODEL_NAME = "LinearRegression"
TRANSFORMATION_NAME = "Yeo-Johnson"
SCALING_NAME = "StandardScaler"


def create_preprocessor():

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "power_and_scale",
                PowerTransformer(method="yeo-johnson", standardize=False),
                SKEWED_FEATURES,
            ),
            ("scale_only", StandardScaler(), SCALING_FEATURES),
        ],
        remainder="passthrough",
    )

    return preprocessor


def main():

    train_df, test_df = load_data(TRAIN_PATH, TEST_PATH, REMOVED_FEATURES)

    X_train, X_test, y_train, y_test = prepare_features(
        train_df,
        test_df,
        TARGET,
    )

    preprocessor = create_preprocessor()

    model = create_model(preprocessor, LinearRegression())

    model.fit(X_train, y_train)

    metrics = evaluate_model(model, X_test, y_test)

    results = {
        "model": MODEL_NAME,
        "num_of_features": len(X_train.columns),
        "scaling": SCALING_NAME,
        "transformation": TRANSFORMATION_NAME,
        **metrics,
    }

    save_experiment(results, "experiments/results.csv")


if __name__ == "__main__":
    main()
