from pathlib import Path

from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PowerTransformer, StandardScaler

from src.modeling.training_utils import (
    main_pipeline,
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

if __name__ == "__main__":
    main_pipeline(
        REMOVED_FEATURES,
        LinearRegression(),
        "LinearRegression",
        PowerTransformer(method="yeo-johnson", standardize=False),
        StandardScaler(),
    )
