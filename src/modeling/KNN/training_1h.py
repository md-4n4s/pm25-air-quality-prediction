from pathlib import Path

from sklearn.neighbors import KNeighborsRegressor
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
    "pm25_lag_12h",
    "pm25_lag_6h",
    "pm25_lag_3h",
    "pm25_roll_mean_24h",
    "pm25_roll_mean_12h",
    "pm25_roll_mean_6h",
    "pm25_roll_max_24h",
    "city_Islamabad/Rawalpindi",
    "city_Karachi",
    "city_Lahore",
    "city_Peshawar",
    "city_Quetta",
    "temperature",
    "dewpoint",
    "season_Autumn",
    "season_Winter",
    "season_Summer",
    "season_Spring",
    "day_of_month_sin",
    "day_of_month_cos",
    "day_of_week_Monday",
    "day_of_week_Tuesday",
    "day_of_week_Wednesday",
    "day_of_week_Thursday",
    "day_of_week_Friday",
    "day_of_week_Saturday",
    "day_of_week_Sunday",
    "month_sin",
    "month_cos",
    "sensor_id_13192751",
    "sensor_id_13181992",
    "sensor_id_13238783",
    "sensor_id_13154528",
    "sensor_id_13192746",
    "sensor_id_13229207",
    "sensor_id_13190993",
    "sensor_id_13229187",
    "sensor_id_13340547",
    "sensor_id_13219419",
    "sensor_id_13368464",
    "sensor_id_13387396",
    "sensor_id_13351512",
    "sensor_id_13408226",
    "sensor_id_13349151",
]

if __name__ == "__main__":
    main_pipeline(
        REMOVED_FEATURES,
        KNeighborsRegressor(
            n_neighbors=5,
            weights="uniform",
            metric="euclidean",
            algorithm="auto",
        ),
        "KNN",
        PowerTransformer(method="yeo-johnson", standardize=False),
        StandardScaler(),
    )
