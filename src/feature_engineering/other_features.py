import numpy as np
import pandas as pd


def create_useful_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create the extra features that are not time-based.

    Creates `city`, `pm25_trend` and `rain_indicator`. The trend feature needs
    `datetime_local`, so the temporal features must be created first.

    Args:
        df (pd.DataFrame): Data with `station_name`, `sensor_id`,
            `datetime_local`, `pm25` and `precipitation`.

    Returns:
        pd.DataFrame: A new DataFrame, sorted by `sensor_id` and
        `datetime_local`, with the three features added.
    """
    df = create_city_feature(df)

    df = create_pm25_trend_feature(df)

    df = create_rain_indicator_feature(df)

    return df


def create_city_feature(df: pd.DataFrame) -> pd.DataFrame:
    """Create `city` from `station_name` using a manual mapping.

    Maps the 15 stations to five city groups. Islamabad and Rawalpindi are
    combined into one group. Keys must match the raw station names exactly,
    including the trailing space in "WWF Office ". A station that is not in
    the mapping gets a missing value (NaN).

    Args:
        df (pd.DataFrame): Data with a `station_name` column.

    Returns:
        pd.DataFrame: The same DataFrame with the `city` column added.
    """
    station_to_city = {
        "Learning Alliance Intl. DHA": "Lahore",
        "Rawalpindi Women University": "Islamabad/Rawalpindi",
        "WASA Head Office 1": "Islamabad/Rawalpindi",
        "Model Town": "Lahore",
        "E11/4 Sector Islamabad": "Islamabad/Rawalpindi",
        "Abasyn University": "Peshawar",
        "IMSciences Institute Peshwar": "Peshawar",
        "WWF Office ": "Peshawar",
        "Gulberg III": "Lahore",
        "University of Balochistan": "Quetta",
        "G3 Engineering Consultancy, Quetta": "Quetta",
        "Helping hand Balochestan": "Quetta",
        "Urban Resource Center": "Karachi",
        "Zafar Memon DHA": "Karachi",
        "Asif Gulistan-e-Johar": "Karachi",
    }
    df["city"] = df["station_name"].map(station_to_city)

    return df


def create_pm25_trend_feature(df: pd.DataFrame) -> pd.DataFrame:
    """Create `pm25_trend`, a binary flag for the 3-hour PM2.5 change.

    Compares the current PM2.5 with the value recorded exactly 3 hours earlier
    for the same sensor. The value is 1 if PM2.5 is higher than 3 hours earlier
    and 0 if it is lower or equal. It is missing (NaN) when the earlier value
    does not exist. Missing values are not filled here.

    Args:
        df (pd.DataFrame): Data with `sensor_id`, `datetime_local` and `pm25`.

    Returns:
        pd.DataFrame: A new DataFrame, sorted by `sensor_id` and
        `datetime_local`, with `pm25_trend` added.
    """
    df = df.sort_values(["sensor_id", "datetime_local"]).reset_index(drop=True)

    previous = df[["sensor_id", "datetime_local", "pm25"]].copy()

    previous["datetime_local"] += pd.Timedelta(hours=3)

    previous = previous.rename(columns={"pm25": "pm25_previous_3h"})

    df = df.merge(
        previous, on=["sensor_id", "datetime_local"], how="left", validate="one_to_one"
    )

    # Calculate binary trend
    # 1 = PM2.5 is higher than 3 hours earlier, 0 = lower or equal.
    # Stays NaN when the 3-hour-earlier value is missing.
    df["pm25_trend"] = np.where(
        df["pm25_previous_3h"].isna(),
        np.nan,
        (df["pm25"] > df["pm25_previous_3h"]).astype(float),
    )

    # Remove temporary column
    df = df.drop(columns=["pm25_previous_3h"])

    return df


def create_rain_indicator_feature(df: pd.DataFrame) -> pd.DataFrame:
    """Create `rain_indicator`, a binary flag for a rainy hour.

    The value is 1 if `precipitation` is above 0.1 mm and 0 otherwise. The
    threshold ignores the many tiny precipitation values that are probably
    noise.

    Args:
        df (pd.DataFrame): Data with a `precipitation` column.

    Returns:
        pd.DataFrame: The same DataFrame with the `rain_indicator` column added.
    """
    df["rain_indicator"] = (df["precipitation"] > 0.1).astype(int)

    return df
