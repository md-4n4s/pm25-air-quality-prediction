import numpy as np
import pandas as pd


def create_rolling_statistics_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create rolling PM2.5 statistics from past measurements.

        Adds seven features, calculated separately for each sensor: the mean over
        3, 6, 12 and 24 hours, and the standard deviation, maximum and minimum over
        24 hours. The windows end just before the current row (`closed="left"`), so
        only earlier measurements are used and there is no future-data leakage.

        A value is calculated only when the window holds a minimum number of
        readings: 1 of 3 hours for the 3-hour mean, 3 of 6 for the 6-hour mean,
        6 of 12 for the 12-hour mean, and 12 of 24 for the 24-hour features.
        Otherwise, the value is missing (NaN).

        Args:
            df (pd.DataFrame): Data with `sensor_id`, `datetime_local` and `pm25`.

        Returns:
            pd.DataFrame: A new DataFrame, sorted by `sensor_id` and
            `datetime_local`, with the seven rolling statistics columns added.
    """
    df = df.sort_values(["sensor_id", "datetime_local"]).reset_index(drop=True)

    rolling_features = [
        ("3h", "pm25_roll_mean_3h", "mean", 1),
        ("6h", "pm25_roll_mean_6h", "mean", 3),
        ("12h", "pm25_roll_mean_12h", "mean", 6),
        ("24h", "pm25_roll_mean_24h", "mean", 12),
        ("24h", "pm25_roll_std_24h", "std", 12),
        ("24h", "pm25_roll_max_24h", "max", 12),
        ("24h", "pm25_roll_min_24h", "min", 12),
    ]

    # Time-based windows are used instead of row counts, so missing hours are handled correctly.
    for window, feature, statistic, min_periods in rolling_features:

        df[feature] = np.nan

        for sensor_id, group in df.groupby("sensor_id", sort=False):
            historical_pm25 = pd.Series(
                group["pm25"].to_numpy(), index=pd.DatetimeIndex(group["datetime_local"])
            )

            rolling_values = historical_pm25.rolling(
                window=window, closed="left", min_periods=min_periods
            ).agg(statistic)

            df.loc[group.index, feature] = rolling_values.to_numpy()

    return df
