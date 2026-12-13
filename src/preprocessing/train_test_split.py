import pandas as pd

from src.preprocessing.data_cleaning import drop_cols


def split_data(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split the data into training and test sets in chronological order.

    The training set covers the first year (2025-06-24 to 2026-06-23) and the
    test set covers everything after it (from 2026-06-24). All sensors are
    split at the same date, so the test set always comes after the training
    set in time. No validation set is created. The date columns
    `datetime_utc` and `datetime_local` are dropped from both sets after
    splitting.

    Args:
        df (pd.DataFrame): Cleaned data with `datetime_utc`, `datetime_local`
            and `sensor_id`.

    Returns:
        Tuple[pd.DataFrame, pd.DataFrame]: The training set and the test set.
    """
    df = df.sort_values(["datetime_utc", "sensor_id"]).reset_index(drop=True)

    train_start = "2025-06-24"
    test_start = "2026-06-24"

    train_df = df[(df["datetime_utc"] >= train_start) & (df["datetime_utc"] < test_start)]

    test_df = df[[df["datetime_utc"] >= test_start]].copy()

    train_df = drop_cols(train_df, ["datetime_utc", "datetime_local"])
    test_df = drop_cols(test_df, ["datetime_utc", "datetime_local"])

    return train_df, test_df
