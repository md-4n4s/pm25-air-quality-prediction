import pandas as pd

from src.feature_engineering.lag_features import create_lag_feature
from src.feature_engineering.other_features import create_useful_features
from src.feature_engineering.rolling_statistics_features import (
    create_rolling_statistics_features,
)
from src.feature_engineering.target_creation import create_target
from src.feature_engineering.temporal_features import create_temporal_features


def main():
    df = pd.read_csv(
        "../data/raw_merged/pakistan_pm25_weather_merged.csv",
        parse_dates=["datetime_utc"],
    )

    df = create_temporal_features(df)

    df = create_target(df)

    df = create_lag_feature(df, [1, 2, 3, 6, 12, 24])

    df = create_rolling_statistics_features(df)

    df = create_useful_features(df)

    df.to_csv("../data/features/final_features.csv")


if __name__ == "__main__":
    main()
