import pandas as pd


def create_lag_feature(df: pd.DataFrame, hours_required: list[int]) -> pd.DataFrame:
    """Create PM2.5 lag features for the requested number of hours.

        For each value in `hours_required`, adds a column `pm25_lag_{hours}h` that
        holds the PM2.5 value recorded exactly that many hours earlier for the same
        sensor. The match uses the timestamp, not the row position, so missing hours
        give a missing value (NaN) instead of a wrong one.

        Args:
            df (pd.DataFrame): Data with `sensor_id`, `datetime_local` and `pm25`.
            hours_required (list[int]): Lag sizes in hours, for example
                [1, 2, 3, 6, 12, 24].

        Returns:
            pd.DataFrame: A new DataFrame, sorted by `sensor_id` and
            `datetime_local`, with one lag column added per value in
            `hours_required`.
    """
    df = df.sort_values(["sensor_id", "datetime_local"]).reset_index(drop=True)

    history = df[["sensor_id", "datetime_local", "pm25"]].copy()

    # Each lag is built by moving timestamps forward, so a row at time t is matched with
    # the PM2.5 value recorded `hours` earlier for the same sensor
    for hours in hours_required:
        lag = history.copy()
        lag["datetime_local"] += pd.Timedelta(hours=hours)

        df = df.merge(
            lag.rename(columns={"pm25": f"pm25_lag_{hours}h"}),
            on=["sensor_id", "datetime_local"],
            how="left",
            validate="one_to_one",
        )

    return df
