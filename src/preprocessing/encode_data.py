import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder


def one_hot_encoding(df: pd.DataFrame, categorical_col: list[str]) -> pd.DataFrame:
    """One-hot encode the given categorical columns.

    Each category becomes its own 0/1 column, named `<column>_<category>`, and
    the original columns are removed. Categories not seen when fitting are
    ignored (all zeros). The encoder is fitted on the data passed in, so call
    this once on the full dataset before the train/test split. Calling it
    separately on the training and test sets can give different columns.

    Args:
        df (pd.DataFrame): Input data.
        categorical_col (list[str]): Names of the columns to encode.

    Returns:
        pd.DataFrame: A new DataFrame with the encoded columns instead of the
        original categorical columns.
    """
    encoder = OneHotEncoder(
        sparse_output=False,
        handle_unknown="ignore",
    )

    encoded = encoder.fit_transform(df[categorical_col])

    encoded_df = pd.DataFrame(
        encoded,
        columns=encoder.get_feature_names_out(categorical_col),
        index=df.index,
    )

    df = df.drop(columns=categorical_col)

    df = pd.concat([df, encoded_df], axis=1)

    return df


def cyclic_encoding(df: pd.DataFrame, categorical_col: dict[str, int]) -> pd.DataFrame:
    """Encode cyclical columns as sine and cosine pairs.

    For each column, creates `<column>_sin` and `<column>_cos` from the
    value and the length of its cycle, then removes the original column. This
    way the last and first values of a cycle (for example hour 23 and hour 0)
    end up close together. Both new columns stay between -1 and 1.

    Args:
        df (pd.DataFrame): Input data. New columns are also added to this
            DataFrame in place.
        categorical_col (Dict[str, int]): Maps each column name to the length
            of its cycle, for example {"month": 12, "hour_of_day": 24}.

    Returns:
        pd.DataFrame: A new DataFrame with the sine and cosine columns instead
        of the original columns.
    """
    for col, period in categorical_col.items():
        df[f"{col}_sin"] = np.sin(2 * np.pi * df[col] / period)
        df[f"{col}_cos"] = np.cos(2 * np.pi * df[col] / period)

    df = df.drop(columns=categorical_col.keys())

    return df


def cyclic_encoding_day_of_month(df: pd.DataFrame) -> pd.DataFrame:
    """Encode the day of the month as `day_of_month_sin` and `day_of_month_cos`.

    The cycle length is the real number of days in each calendar month (28 to
    31), not a fixed 31. Day 1 is at the start of the cycle. The original
    `day_of_month` column is removed.

    Args:
        df (pd.DataFrame): Data with `datetime_local` and `day_of_month`.

    Returns:
        pd.DataFrame: A new DataFrame with the two new columns and without
        `day_of_month`.
    """
    days_in_month = df["datetime_local"].dt.days_in_month
    day = df["datetime_local"].dt.day - 1

    df["day_of_month_sin"] = np.sin(2 * np.pi * day / days_in_month)

    df["day_of_month_cos"] = np.cos(2 * np.pi * day / days_in_month)

    df = df.drop(columns=["day_of_month"])

    return df
