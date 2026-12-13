import pandas as pd


def create_target(df: pd.DataFrame) -> pd.DataFrame:
    """Create both prediction targets.

        Adds `pm25_target_1h` and `pm25_target_24h`, the PM2.5 value recorded
        1 hour and 24 hours after each row. Rows rely on `datetime_local`, so
        the temporal features must be created first.

        Args:
            df (pd.DataFrame): Data with `sensor_id`, `datetime_local` and `pm25`.

        Returns:
            pd.DataFrame: A new DataFrame, sorted by `sensor_id` and
            `datetime_local`, with the two target columns added.
    """
    df = create_pm25_target_1h(df)
    df = create_pm25_target_24h(df)

    return df

def create_pm25_target_1h(df: pd.DataFrame) -> pd.DataFrame:
    """Create `pm25_target_1h`, the PM2.5 value recorded 1 hour later.

        Each row is matched, within the same sensor, with the reading at exactly
        one hour later. The match uses the timestamp, not the row position, so
        missing hours give a missing target (NaN) instead of a wrong value.

        Args:
            df (pd.DataFrame): Data with `sensor_id`, `datetime_local` and `pm25`.

        Returns:
            pd.DataFrame: A new DataFrame, sorted by `sensor_id` and
            `datetime_local`, with `pm25_target_1h` added.
    """
    df = df.sort_values(["sensor_id", "datetime_local"]).reset_index(drop=True)

    future = df[["sensor_id", "datetime_local", "pm25"]].copy()

    future_1h = future.copy()
    # Move timestamps back by 1 hour, so a row at time t is matched with the PM2.5 value at t + 1 hour
    future_1h["datetime_local"] -= pd.Timedelta(hours=1)

    df = df.merge(
        future_1h.rename(columns={"pm25": "pm25_target_1h"}),
        on=["sensor_id", "datetime_local"],
        how="left",
        validate="one_to_one",
    )

    return df

def create_pm25_target_24h(df: pd.DataFrame) -> pd.DataFrame:
    """Create `pm25_target_24h`, the PM2.5 value recorded 24 hours later.

        Each row is matched, within the same sensor, with the reading at exactly
        24 hours later. The match uses the timestamp, not the row position, so
        missing hours give a missing target (NaN) instead of a wrong value.

        Args:
            df (pd.DataFrame): Data with `sensor_id`, `datetime_local` and `pm25`.

        Returns:
            pd.DataFrame: A new DataFrame, sorted by `sensor_id` and
            `datetime_local`, with `pm25_target_24h` added.
    """
    df = df.sort_values(["sensor_id", "datetime_local"]).reset_index(drop=True)

    future = df[["sensor_id", "datetime_local", "pm25"]].copy()

    # 24-hour-ahead target: same method as the 1-hour target, with a 24-hour shift
    future_24h = future.copy()
    future_24h["datetime_local"] -= pd.Timedelta(hours=24)

    df = df.merge(
        future_24h.rename(columns={"pm25": "pm25_target_24h"}),
        on=["sensor_id", "datetime_local"],
        how="left",
        validate="one_to_one",
    )

    return df
