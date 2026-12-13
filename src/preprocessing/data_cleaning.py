import numpy as np
import pandas as pd


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean the engineered dataset.

    Runs the cleaning steps in order:
      1. Drop the columns that are not needed: `location_id`,
         `station_name` and `unit`.
      2. Fill missing lag, rolling statistics and trend values (forward fill,
         plus historical means for the lag features).
      3. Drop the rows that still have a missing lag, rolling or trend value.

    All fills run before any row is dropped. Rows with a missing target are
    not dropped here.

    Args:
        df (pd.DataFrame): The engineered data, with `city` already created.

    Returns:
        pd.DataFrame: The cleaned data.
    """
    df = drop_cols(df, ["location_id", "station_name", "unit"])

    df = handle_lag_features_missing(df)

    df = handle_rolling_statistics_missing(df)

    df = handle_pm25_trend_missing(df)

    df = drop_rows_with_missing_features(df)

    return df


def drop_cols(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Drop the given columns.

    Args:
        df (pd.DataFrame): Input data.
        cols (list): Names of the columns to remove.

    Returns:
        pd.DataFrame: A new DataFrame without those columns.
    """
    df = df.drop(cols, axis=1)

    return df


def drop_rows_by_missing(df: pd.DataFrame, cols: list) -> pd.DataFrame:
    """Drop the rows that have a missing value in any of the given columns.

    Args:
        df (pd.DataFrame): Input data.
        cols (list): Names of the columns to check for missing values.

    Returns:
        pd.DataFrame: A new DataFrame without those rows. The index is not
        reset, so it can have gaps.
    """
    df = df.dropna(subset=cols)

    return df


def historical_rolling_mean(values: pd.Series, timestamps: pd.Series) -> np.ndarray:
    """Calculate a 30-day rolling mean that uses only earlier values.

    The window ends just before each row (`closed="left"`), so the current
    value and future values are never included. A mean is returned as soon as
    one earlier value exists (`min_periods=1`). Missing values in `values` are
    ignored, and rows with no earlier value get NaN.

    Args:
        values (pd.Series): Values to average, ordered by time.
        timestamps (pd.Series): Datetime of each value, in the same order.

    Returns:
        np.ndarray: The rolling mean for each row, in the same order.
    """
    series = pd.Series(values.to_numpy(), index=pd.DatetimeIndex(timestamps))
    return series.rolling("30D", closed="left", min_periods=1).mean().to_numpy()


def handle_lag_features_missing(df: pd.DataFrame) -> pd.DataFrame:
    """Fill missing values in the six lag features.

    Uses only earlier data, so no future measurements are used:
      1. Forward fill within each sensor, limited to one missing row.
      2. Historical conditional mean: a 30-day rolling mean of the lag
         feature, first for the same sensor, weekday and hour, then (for
         values still missing) for the same sensor only. The means are
         calculated from the values left after step 1, not from values filled
         in step 2.
    Rows that are still missing after both steps are not dropped here; use
    `drop_rows_with_missing_features` for that.

    Args:
        df (pd.DataFrame): Data with `sensor_id`, `datetime_local`,
            `day_of_week`, `hour_of_day` and the six `pm25_lag_*h` columns.

    Returns:
        pd.DataFrame: A new DataFrame, sorted by `sensor_id` and
        `datetime_local`, with missing lag values filled where possible.
    """
    df = df.sort_values(["sensor_id", "datetime_local"]).reset_index(drop=True)

    lag_columns = [
        "pm25_lag_1h",
        "pm25_lag_2h",
        "pm25_lag_3h",
        "pm25_lag_6h",
        "pm25_lag_12h",
        "pm25_lag_24h",
    ]

    df[lag_columns] = df.groupby("sensor_id")[lag_columns].ffill(limit=1)

    for col in lag_columns:

        # Preserve original observed values as the imputation source
        original = df[col].copy()

        # First: sensor + day of week + hour
        groups = df.groupby(
            ["sensor_id", "day_of_week", "hour_of_day"], sort=False
        ).indices

        for positions in groups.values():
            means = historical_rolling_mean(
                original.iloc[positions], df["datetime_local"].iloc[positions]
            )

            missing = original.iloc[positions].isna().to_numpy()
            # Fill only rows that are missing and have at least one earlier value to average
            fillable = missing & ~np.isnan(means)

            df.loc[positions[fillable], col] = means[fillable]

        # Second: sensor-level historical mean for remaining missing values
        sensor_groups = df.groupby("sensor_id", sort=False).indices

        for positions in sensor_groups.values():
            means = historical_rolling_mean(
                original.iloc[positions], df["datetime_local"].iloc[positions]
            )

            missing = df[col].iloc[positions].isna().to_numpy()
            fillable = missing & ~np.isnan(means)

            df.loc[positions[fillable], col] = means[fillable]

    return df


def handle_rolling_statistics_missing(df: pd.DataFrame) -> pd.DataFrame:
    """Fill missing values in the seven rolling statistics features.

    Forward fills within each sensor, limited to one missing row, using only
    the previous row's value. Rows that are still missing are not dropped
    here; use `drop_rows_with_missing_features` for that.

    Args:
        df (pd.DataFrame): Data with `sensor_id`, `datetime_local` and the
            seven `pm25_roll_*` columns.

    Returns:
        pd.DataFrame: A new DataFrame, sorted by `sensor_id` and
        `datetime_local`, with single missing values filled.
    """
    df = df.sort_values(["sensor_id", "datetime_local"]).reset_index(drop=True)

    rolling_columns = [
        "pm25_roll_mean_3h",
        "pm25_roll_mean_6h",
        "pm25_roll_mean_12h",
        "pm25_roll_mean_24h",
        "pm25_roll_std_24h",
        "pm25_roll_max_24h",
        "pm25_roll_min_24h",
    ]

    # Forward fill at most one consecutive missing value per sensor
    df[rolling_columns] = df.groupby("sensor_id")[rolling_columns].ffill(limit=1)

    return df


def handle_pm25_trend_missing(df: pd.DataFrame) -> pd.DataFrame:
    """Fill missing values in `pm25_trend`.

    Forward fills within each sensor, limited to one missing row, using only
    the previous row's value. Rows that are still missing are not dropped
    here; use `drop_rows_with_missing_features` for that.

    Args:
        df (pd.DataFrame): Data with `sensor_id`, `datetime_local` and
            `pm25_trend`.

    Returns:
        pd.DataFrame: A new DataFrame, sorted by `sensor_id` and
        `datetime_local`, with single missing values filled.
    """
    df = df.sort_values(["sensor_id", "datetime_local"]).reset_index(drop=True)

    # Forward fill at most one consecutive missing value per sensor
    df["pm25_trend"] = df.groupby("sensor_id")["pm25_trend"].ffill(limit=1)

    return df


def drop_rows_with_missing_features(df: pd.DataFrame) -> pd.DataFrame:
    """Drop rows that still have a missing lag, rolling or trend value.

    Run this after the three `handle_..._missing` functions, so every
    forward fill happens before any row is removed.

    Args:
        df (pd.DataFrame): Data with the six lag, seven rolling and trend
            columns.

    Returns:
        pd.DataFrame: A new DataFrame without those rows, with the index
        reset.
    """
    feature_columns = [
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
        "pm25_trend",
    ]
    df = drop_rows_by_missing(df, feature_columns)

    return df.reset_index(drop=True)
