import pandas as pd


def create_temporal_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create the local-time features used for modeling.

    Converts `datetime_utc` to Pakistan local time (Asia/Karachi), creates
    `month`, `hour_of_day`, `day_of_week`, `day_of_month`, `season`, and
    `weekend_indicator` from it.
    The input DataFrame is modified in place.

    Args:
        df (pd.DataFrame): Data with a timezone-aware `datetime_utc` column.

    Returns:
        pd.DataFrame: The same DataFrame with the new columns added.
    """
    df["datetime_local"] = df["datetime_utc"].dt.tz_convert("Asia/Karachi")
    df = create_month_feature(df)
    df = create_hour_of_day_feature(df)
    df = create_day_of_week_feature(df)
    df = create_day_of_month_feature(df)
    df = create_season_feature(df)
    df = create_weekend_indicator_feature(df)

    return df


def create_month_feature(df: pd.DataFrame) -> pd.DataFrame:
    """Create `month` (1-12) from the local datetime.

    Args:
        df (pd.DataFrame): Data with a `datetime_local` column.

    Returns:
        pd.DataFrame: The data with the `month` column added.
    """
    df["month"] = df["datetime_local"].dt.month

    return df


def create_hour_of_day_feature(df: pd.DataFrame) -> pd.DataFrame:
    """Create `hour_of_day` (0-23) from the local datetime.

    Args:
        df (pd.DataFrame): Data with a `datetime_local` column.

    Returns:
        pd.DataFrame: The data with the `hour_of_day` column added.
    """
    df["hour_of_day"] = df["datetime_local"].dt.hour

    return df


def create_day_of_week_feature(df: pd.DataFrame) -> pd.DataFrame:
    """Create `day_of_week` as the English weekday name (Monday-Sunday).

    Args:
        df (pd.DataFrame): Data with a `datetime_local` column.

    Returns:
        pd.DataFrame: The data with the `day_of_week` column added.
    """
    df["day_of_week"] = df["datetime_local"].dt.day_name()

    return df


def create_day_of_month_feature(df: pd.DataFrame) -> pd.DataFrame:
    """Create `day_of_month` (1-31) from the local datetime.

    Args:
        df (pd.DataFrame): Data with a `datetime_local` column.

    Returns:
        pd.DataFrame: The data with the `day_of_month` column added.
    """
    df["day_of_month"] = df["datetime_local"].dt.day

    return df


def create_season_feature(df: pd.DataFrame) -> pd.DataFrame:
    """Create `season` from `month` using a custom grouping.

    Winter = December-February, Spring = March-April, Summer = May-August,
    Autumn = September-November. This is not the standard meteorological
    definition.

    Args:
        df (pd.DataFrame): Data with a `month` column.

    Returns:
        pd.DataFrame: The data with the `season` column added.
    """
    season_mapping = {
        12: "Winter",
        1: "Winter",
        2: "Winter",
        3: "Spring",
        4: "Spring",
        5: "Summer",
        6: "Summer",
        7: "Summer",
        8: "Summer",
        9: "Autumn",
        10: "Autumn",
        11: "Autumn",
    }
    df["season"] = df["month"].map(season_mapping)

    return df


def create_weekend_indicator_feature(df: pd.DataFrame) -> pd.DataFrame:
    """Create `weekend_indicator` from `day_of_week`.

    Saturday and Sunday are marked 1 (weekend). All other days are 0.

    Args:
        df (pd.DataFrame): Data with a `day_of_week` column.

    Returns:
        pd.DataFrame: The data with the `weekend_indicator` column added.
    """
    weekend_mapping = {
        "Monday": 0,
        "Tuesday": 0,
        "Wednesday": 0,
        "Thursday": 0,
        "Friday": 0,
        "Saturday": 1,
        "Sunday": 1,
    }
    df["weekend_indicator"] = df["day_of_week"].map(weekend_mapping)

    return df
