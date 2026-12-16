"""Tests for the preprocessing scripts (cleaning, encoding and train/test split).

Run from the project root:

    pytest tests/test_preprocessing.py -v

All tests use small synthetic data, so they run in a few seconds and need no
real files. The pipeline tests build their input with your feature engineering
functions, so they also check that the two stages work together.

The synthetic data starts on 2026-06-21 00:00 UTC and lasts 7 days, so it
crosses the train/test split date (2026-06-24) used in `split_data`.
"""

import numpy as np
import pandas as pd
import pytest

from src.feature_engineering.lag_features import create_lag_feature
from src.feature_engineering.other_features import create_useful_features
from src.feature_engineering.rolling_statistics_features import (
    create_rolling_statistics_features,
)
from src.feature_engineering.target_creation import create_target
from src.feature_engineering.temporal_features import (
    create_season_feature,
    create_temporal_features,
    create_weekend_indicator_feature,
)
from src.preprocessing.data_cleaning import (
    clean_data,
    drop_cols,
    drop_rows_by_missing,
    drop_rows_with_missing_features,
    handle_lag_features_missing,
    handle_pm25_trend_missing,
    handle_rolling_statistics_missing,
    historical_rolling_mean,
)
from src.preprocessing.encode_data import (
    cyclic_encoding,
    cyclic_encoding_day_of_month,
    one_hot_encoding,
)
from src.preprocessing.train_test_split import split_data

START = pd.Timestamp("2026-06-21 00:00", tz="UTC")
LAG_HOURS = [1, 2, 3, 6, 12, 24]
LAG_COLUMNS = [f"pm25_lag_{h}h" for h in LAG_HOURS]
ROLLING_COLUMNS = [
    "pm25_roll_mean_3h",
    "pm25_roll_mean_6h",
    "pm25_roll_mean_12h",
    "pm25_roll_mean_24h",
    "pm25_roll_std_24h",
    "pm25_roll_max_24h",
    "pm25_roll_min_24h",
]
FEATURE_COLUMNS = LAG_COLUMNS + ROLLING_COLUMNS + ["pm25_trend"]
NOMINAL_CATEGORIES = ["sensor_id", "city", "day_of_week", "season"]
CYCLING_CATEGORIES = {"month": 12, "hour_of_day": 24}
N_HOURS = 168  # 7 days
SENSOR_STATIONS = {1: "Model Town", 2: "Urban Resource Center"}  # Lahore, Karachi


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
def make_raw(n_hours=N_HOURS, sensors=(1, 2)):
    """Raw hourly data like the merged dataset. Sensor 1 has pm25 = 1000 + hour,
    sensor 2 has 2000 + hour, so values from different sensors are easy to tell apart.
    """
    frames = []
    for sensor in sensors:
        frames.append(
            pd.DataFrame(
                {
                    "sensor_id": sensor,
                    "location_id": 100 + sensor,
                    "station_name": SENSOR_STATIONS[sensor],
                    "datetime_utc": pd.date_range(START, periods=n_hours, freq="h"),
                    "pm25": np.arange(n_hours) + 1000.0 * sensor,
                    "temperature": 25.0,
                    "precipitation": 0.0,
                    "unit": "µg/m³",
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def drop_hours(df, sensor, hours):
    """Remove the given hours (0 = START) of one sensor to create data gaps."""
    times = [START + pd.Timedelta(hours=h) for h in hours]
    remove = (df["sensor_id"] == sensor) & df["datetime_utc"].isin(times)
    return df[~remove].reset_index(drop=True)


def engineer(raw):
    """Feature engineering, in the same order as the feature engineering main script."""
    df = create_temporal_features(raw.copy())
    df = create_season_feature(df)
    df = create_weekend_indicator_feature(df)
    df = create_target(df)
    df = create_lag_feature(df, LAG_HOURS)
    df = create_rolling_statistics_features(df)
    df = create_useful_features(df)
    return df


def run_preprocessing(df):
    """Same order as the preprocessing main script, but returns the results
    instead of writing files. Keep this in sync with your main script."""
    df = clean_data(df)

    predict_1h_data = drop_rows_by_missing(df, ["pm25_target_1h"])
    predict_1h_data = drop_cols(predict_1h_data, ["pm25_target_24h"])
    predict_24h_data = drop_rows_by_missing(df, ["pm25_target_24h"])
    predict_24h_data = drop_cols(predict_24h_data, ["pm25_target_1h"])

    p1d = predict_1h_data.copy()
    p24d = predict_24h_data.copy()

    train_1h, test_1h = split_data(predict_1h_data)
    train_24h, test_24h = split_data(predict_24h_data)

    p1d = one_hot_encoding(p1d, NOMINAL_CATEGORIES)
    p1d = cyclic_encoding(p1d, CYCLING_CATEGORIES)
    p1d = cyclic_encoding_day_of_month(p1d)
    p24d = one_hot_encoding(p24d, NOMINAL_CATEGORIES)
    p24d = cyclic_encoding(p24d, CYCLING_CATEGORIES)
    p24d = cyclic_encoding_day_of_month(p24d)

    enc_train_1h, enc_test_1h = split_data(p1d)
    enc_train_24h, enc_test_24h = split_data(p24d)

    return {
        "clean": df,
        "data_1h": predict_1h_data,
        "data_24h": predict_24h_data,
        "train_1h": train_1h,
        "test_1h": test_1h,
        "train_24h": train_24h,
        "test_24h": test_24h,
        "enc_train_1h": enc_train_1h,
        "enc_test_1h": enc_test_1h,
        "enc_train_24h": enc_train_24h,
        "enc_test_24h": enc_test_24h,
    }


def lag_frame(n_hours=30, sensors=(1,)):
    """Minimal data for the lag imputation tests. Every lag column of sensor s
    holds 100*s + row number, so each value is unique and easy to follow."""
    frames = []
    for sensor in sensors:
        d = pd.DataFrame(
            {
                "sensor_id": sensor,
                "datetime_local": pd.date_range(
                    "2026-01-05", periods=n_hours, freq="h", tz="Asia/Karachi"
                ),
            }
        )
        d["day_of_week"] = d["datetime_local"].dt.day_name()
        d["hour_of_day"] = d["datetime_local"].dt.hour
        for column in LAG_COLUMNS:
            d[column] = np.arange(n_hours) + 100.0 * sensor
        frames.append(d)
    return pd.concat(frames, ignore_index=True)


def column_frame(columns, n_hours=20, sensors=(1,)):
    """Minimal data with the given columns (used for rolling and trend tests)."""
    frames = []
    for sensor in sensors:
        d = pd.DataFrame(
            {
                "sensor_id": sensor,
                "datetime_local": pd.date_range(
                    "2026-01-05", periods=n_hours, freq="h", tz="Asia/Karachi"
                ),
            }
        )
        for column in columns:
            d[column] = np.arange(n_hours) + 100.0 * sensor
        frames.append(d)
    return pd.concat(frames, ignore_index=True)


@pytest.fixture(scope="module")
def engineered():
    return engineer(make_raw())


@pytest.fixture(scope="module")
def results(engineered):
    return run_preprocessing(engineered.copy())


# ----------------------------------------------------------------------------
# Small cleaning helpers
# ----------------------------------------------------------------------------
class TestDropHelpers:
    def test_drop_cols_removes_only_the_given_columns(self):
        df = pd.DataFrame({"a": [1], "b": [2], "c": [3]})
        assert list(drop_cols(df, ["a", "c"]).columns) == ["b"]

    def test_drop_rows_by_missing_checks_only_the_given_columns(self):
        df = pd.DataFrame({"a": [1.0, np.nan, 3.0, 4.0], "b": [1.0, 2.0, np.nan, 4.0]})
        out = drop_rows_by_missing(df, ["a"])
        assert out.index.tolist() == [
            0,
            2,
            3,
        ]  # row 2 has NaN in b, but b is not checked

    def test_drop_rows_with_missing_features_resets_the_index(self):
        df = pd.DataFrame({c: [1.0, 2.0, 3.0] for c in FEATURE_COLUMNS})
        df["pm25_target_1h"] = [1.0, np.nan, 3.0]
        df.loc[0, "pm25_lag_6h"] = np.nan
        out = drop_rows_with_missing_features(df)
        assert len(out) == 2
        assert out.index.tolist() == [0, 1]
        assert out["pm25_target_1h"].isna().sum() == 1  # targets are not checked here

    @pytest.mark.parametrize("column", FEATURE_COLUMNS)
    def test_drop_rows_with_missing_features_checks_every_feature(self, column):
        df = pd.DataFrame({c: [1.0, 2.0] for c in FEATURE_COLUMNS})
        df.loc[1, column] = np.nan
        assert len(drop_rows_with_missing_features(df)) == 1


class TestHistoricalRollingMean:
    def test_uses_only_earlier_values(self):
        times = pd.date_range("2026-01-01", periods=3, freq="D", tz="UTC")
        out = historical_rolling_mean(pd.Series([1.0, 2.0, 3.0]), pd.Series(times))
        assert np.isnan(out[0])  # nothing earlier
        assert out[1] == 1.0  # only the first value
        assert out[2] == pytest.approx(
            1.5
        )  # mean of the first two, not including itself

    def test_window_is_30_days(self):
        times = pd.to_datetime(["2026-01-01", "2026-02-10", "2026-02-11"], utc=True)
        out = historical_rolling_mean(pd.Series([10.0, 20.0, 30.0]), pd.Series(times))
        assert np.isnan(out[1])  # the earlier value is 40 days old
        assert out[2] == 20.0  # only the value from 1 day earlier counts

    def test_ignores_missing_values(self):
        times = pd.date_range("2026-01-01", periods=3, freq="D", tz="UTC")
        out = historical_rolling_mean(pd.Series([4.0, np.nan, 9.0]), pd.Series(times))
        assert out[2] == 4.0


# ----------------------------------------------------------------------------
# Missing values: lag features
# ----------------------------------------------------------------------------
class TestLagMissingValues:
    def test_single_gap_is_forward_filled_with_previous_value(self):
        df = lag_frame()
        df.loc[10, "pm25_lag_1h"] = np.nan
        out = handle_lag_features_missing(df)
        assert out.loc[10, "pm25_lag_1h"] == 109.0  # value of the previous row

    def test_second_missing_value_in_a_row_gets_a_historical_mean(self):
        df = lag_frame()
        df.loc[[10, 11], "pm25_lag_1h"] = np.nan
        out = handle_lag_features_missing(df)
        assert out.loc[10, "pm25_lag_1h"] == 109.0  # forward fill (limit of one row)
        # Row 11: no earlier row with the same weekday and hour, so the sensor-level mean
        # of earlier values is used (rows 0-9 plus the forward-filled row 10)
        assert out.loc[11, "pm25_lag_1h"] == pytest.approx(
            np.mean(list(range(100, 110)) + [109])
        )

    def test_same_weekday_and_hour_is_used_first(self):
        # Every day has the same pattern: lag value = hour * 10 (15 days of hourly data)
        df = lag_frame(n_hours=360)
        df["pm25_lag_1h"] = df["hour_of_day"] * 10.0
        row_hour5, row_hour6 = 10 * 24 + 5, 10 * 24 + 6
        df.loc[[row_hour5, row_hour6], "pm25_lag_1h"] = np.nan
        out = handle_lag_features_missing(df)
        assert out.loc[row_hour5, "pm25_lag_1h"] == 40.0  # forward fill from hour 4
        # Hour 6 is filled with the value from the same weekday and hour one week earlier (60).
        # The sensor-level mean would give a very different number.
        assert out.loc[row_hour6, "pm25_lag_1h"] == 60.0

    def test_first_row_without_history_stays_missing(self):
        df = lag_frame()
        df.loc[0, "pm25_lag_1h"] = np.nan
        assert np.isnan(handle_lag_features_missing(df).loc[0, "pm25_lag_1h"])

    def test_values_are_never_taken_from_another_sensor(self):
        df = lag_frame(sensors=(1, 2))
        first_row_sensor_2 = 30
        df.loc[first_row_sensor_2, "pm25_lag_1h"] = np.nan
        out = handle_lag_features_missing(df)
        assert np.isnan(out.loc[first_row_sensor_2, "pm25_lag_1h"])

    def test_observed_values_are_not_changed(self):
        df = lag_frame()
        df.loc[[10, 11, 20], "pm25_lag_2h"] = np.nan
        out = handle_lag_features_missing(df)
        observed = df["pm25_lag_2h"].notna()
        assert (
            out.loc[observed, "pm25_lag_2h"].tolist()
            == df.loc[observed, "pm25_lag_2h"].tolist()
        )
        assert (
            out["pm25_lag_1h"].tolist() == df["pm25_lag_1h"].tolist()
        )  # other columns untouched

    def test_filled_values_do_not_depend_on_later_rows(self):
        df = lag_frame(n_hours=40)
        df.loc[[20, 21], "pm25_lag_1h"] = np.nan
        changed = df.copy()
        changed.loc[22:, LAG_COLUMNS] = 9999.0  # change everything after the gap
        a = handle_lag_features_missing(df)
        b = handle_lag_features_missing(changed)
        assert a.loc[:21, LAG_COLUMNS].equals(b.loc[:21, LAG_COLUMNS])

    def test_output_is_sorted_by_sensor_and_time(self):
        df = lag_frame(sensors=(1, 2)).sample(frac=1, random_state=1)
        out = handle_lag_features_missing(df)
        assert out.equals(
            out.sort_values(["sensor_id", "datetime_local"]).reset_index(drop=True)
        )


# ----------------------------------------------------------------------------
# Missing values: rolling statistics and trend
# ----------------------------------------------------------------------------
class TestRollingAndTrendMissingValues:
    def test_rolling_single_gap_is_forward_filled(self):
        df = column_frame(ROLLING_COLUMNS)
        df.loc[8, ROLLING_COLUMNS] = np.nan
        out = handle_rolling_statistics_missing(df)
        assert (
            out.loc[8, ROLLING_COLUMNS] == 107.0
        ).all()  # value of row 7 (sensor 1 starts at 100)

    def test_rolling_only_one_row_of_a_longer_gap_is_filled(self):
        df = column_frame(ROLLING_COLUMNS)
        df.loc[[8, 9], "pm25_roll_mean_3h"] = np.nan
        out = handle_rolling_statistics_missing(df)
        assert out.loc[8, "pm25_roll_mean_3h"] == 107.0
        assert np.isnan(out.loc[9, "pm25_roll_mean_3h"])

    def test_rolling_does_not_fill_from_another_sensor(self):
        df = column_frame(ROLLING_COLUMNS, n_hours=20, sensors=(1, 2))
        df.loc[20, "pm25_roll_max_24h"] = np.nan  # first row of sensor 2
        out = handle_rolling_statistics_missing(df)
        assert np.isnan(out.loc[20, "pm25_roll_max_24h"])

    def test_trend_single_gap_is_forward_filled(self):
        df = column_frame(["pm25_trend"])
        df["pm25_trend"] = [0.0, 1.0] * 10
        df.loc[5, "pm25_trend"] = np.nan
        out = handle_pm25_trend_missing(df)
        assert df.loc[4, "pm25_trend"] == 0.0
        assert out.loc[5, "pm25_trend"] == 0.0  # value of the previous row (row 4)

    def test_trend_only_one_row_of_a_longer_gap_is_filled(self):
        df = column_frame(["pm25_trend"])
        df["pm25_trend"] = 1.0
        df.loc[[5, 6], "pm25_trend"] = np.nan
        out = handle_pm25_trend_missing(df)
        assert out.loc[5, "pm25_trend"] == 1.0
        assert np.isnan(out.loc[6, "pm25_trend"])

    def test_trend_does_not_fill_from_another_sensor(self):
        df = column_frame(["pm25_trend"], n_hours=20, sensors=(1, 2))
        df.loc[20, "pm25_trend"] = np.nan
        out = handle_pm25_trend_missing(df)
        assert np.isnan(out.loc[20, "pm25_trend"])


# ----------------------------------------------------------------------------
# clean_data
# ----------------------------------------------------------------------------
class TestCleanData:
    def test_removes_unneeded_columns(self, engineered):
        out = clean_data(engineered.copy())
        for column in ["location_id", "station_name", "unit"]:
            assert column not in out.columns

    def test_no_missing_values_left_in_lag_rolling_and_trend(self, engineered):
        out = clean_data(engineered.copy())
        assert not out[FEATURE_COLUMNS].isna().any().any()

    def test_drops_only_the_first_day_of_each_sensor(self, engineered):
        # The first 24 hours have no 24-hour lag, so they cannot be filled
        out = clean_data(engineered.copy())
        assert len(out) == 2 * (N_HOURS - 24)

    def test_keeps_targets_even_when_missing(self, engineered):
        # Rows with a missing target are removed later, when the two datasets are built
        out = clean_data(engineered.copy())
        assert out["pm25_target_1h"].isna().sum() == 2  # last hour of each sensor
        assert (
            out["pm25_target_24h"].isna().sum() == 2 * 24
        )  # last 24 hours of each sensor

    def test_keeps_datetime_columns_and_engineered_columns(self, engineered):
        out = clean_data(engineered.copy())
        for column in [
            "datetime_utc",
            "datetime_local",
            "city",
            "season",
            "rain_indicator",
            "weekend_indicator",
        ]:
            assert column in out.columns

    def test_output_is_sorted_and_index_is_reset(self, engineered):
        out = clean_data(engineered.copy())
        assert out.index.equals(pd.RangeIndex(len(out)))
        assert out.equals(
            out.sort_values(["sensor_id", "datetime_local"]).reset_index(drop=True)
        )

    def test_single_missing_hour_does_not_lose_rows(self):
        # One hour missing for sensor 1: every affected lag/trend value is a single gap,
        # so forward fill repairs it. The fills must run before any row is dropped.
        df = engineer(drop_hours(make_raw(), sensor=1, hours=[100]))
        out = clean_data(df)
        assert (out["sensor_id"] == 1).sum() == (
            N_HOURS - 24
        ) - 1  # only the missing hour itself
        assert (out["sensor_id"] == 2).sum() == N_HOURS - 24
        assert not out[FEATURE_COLUMNS].isna().any().any()

    def test_two_missing_hours_use_historical_means_and_lose_one_row(self):
        # Hours 110 and 111 missing for sensor 1. Lag gaps of two rows are repaired by the
        # historical mean. The trend gap is two rows long, so only one row can be forward
        # filled and the other is dropped (documents current behaviour).
        df = engineer(drop_hours(make_raw(), sensor=1, hours=[110, 111]))
        out = clean_data(df)
        assert not out[FEATURE_COLUMNS].isna().any().any()
        assert (out["sensor_id"] == 1).sum() == (N_HOURS - 24) - 2 - 1
        assert (out["sensor_id"] == 2).sum() == N_HOURS - 24

    def test_cleaning_does_not_use_future_values(self):
        # Change the last PM2.5 value of every sensor. Filled lag and rolling values must
        # stay the same for every row, so imputation never looks ahead.
        raw = drop_hours(make_raw(), sensor=1, hours=[100, 110, 111])
        changed = raw.copy()
        last_rows = changed.groupby("sensor_id")["datetime_utc"].idxmax()
        changed.loc[last_rows, "pm25"] += 10_000

        a = clean_data(engineer(raw))
        b = clean_data(engineer(changed))

        assert a[["sensor_id", "datetime_utc"]].equals(b[["sensor_id", "datetime_utc"]])
        pd.testing.assert_frame_equal(
            a[LAG_COLUMNS + ROLLING_COLUMNS], b[LAG_COLUMNS + ROLLING_COLUMNS]
        )


# ----------------------------------------------------------------------------
# Encoding
# ----------------------------------------------------------------------------
class TestOneHotEncoding:
    def make_df(self):
        return pd.DataFrame(
            {
                "sensor_id": [1, 2, 1],
                "season": ["Winter", "Summer", "Winter"],
                "pm25": [10.0, 20.0, 30.0],
            },
            index=[10, 11, 12],  # not a default index, to check alignment
        )

    def test_creates_one_column_per_category_and_removes_originals(self):
        out = one_hot_encoding(self.make_df(), ["sensor_id", "season"])
        assert sorted(out.columns) == sorted(
            ["pm25", "sensor_id_1", "sensor_id_2", "season_Summer", "season_Winter"]
        )

    def test_values_are_zero_or_one_with_exactly_one_per_variable(self):
        out = one_hot_encoding(self.make_df(), ["sensor_id", "season"])
        assert set(
            np.unique(
                out[["sensor_id_1", "sensor_id_2", "season_Summer", "season_Winter"]]
            )
        ) == {0.0, 1.0}
        assert (out[["sensor_id_1", "sensor_id_2"]].sum(axis=1) == 1).all()
        assert (out[["season_Summer", "season_Winter"]].sum(axis=1) == 1).all()

    def test_values_stay_with_the_right_rows(self):
        out = one_hot_encoding(self.make_df(), ["sensor_id", "season"])
        assert out.loc[10, "season_Winter"] == 1.0
        assert out.loc[11, "season_Summer"] == 1.0
        assert out.loc[11, "sensor_id_2"] == 1.0
        assert out.loc[10, "pm25"] == 10.0  # other columns are untouched

    def test_other_columns_and_row_count_are_unchanged(self):
        df = self.make_df()
        out = one_hot_encoding(df, ["season"])
        assert len(out) == len(df)
        assert out.index.equals(df.index)
        assert "sensor_id" in out.columns  # not requested, so it stays as it was


class TestCyclicEncoding:
    def test_creates_sin_and_cos_and_removes_originals(self):
        df = pd.DataFrame(
            {"month": [1, 6, 12], "hour_of_day": [0, 12, 23], "pm25": [1.0, 2.0, 3.0]}
        )
        out = cyclic_encoding(df, CYCLING_CATEGORIES)
        assert sorted(out.columns) == sorted(
            ["pm25", "month_sin", "month_cos", "hour_of_day_sin", "hour_of_day_cos"]
        )

    def test_values_are_on_the_unit_circle(self):
        df = pd.DataFrame({"month": range(1, 13), "hour_of_day": list(range(0, 24, 2))})
        out = cyclic_encoding(df, CYCLING_CATEGORIES)
        for name in ["month", "hour_of_day"]:
            radius = out[f"{name}_sin"] ** 2 + out[f"{name}_cos"] ** 2
            assert radius.to_numpy() == pytest.approx(1.0)

    def test_hour_23_is_next_to_hour_0(self):
        df = pd.DataFrame({"hour_of_day": [0, 23, 12]})
        out = cyclic_encoding(df, {"hour_of_day": 24})
        point = lambda i: out.loc[i, ["hour_of_day_sin", "hour_of_day_cos"]].to_numpy(
            dtype=float
        )
        assert np.linalg.norm(point(0) - point(1)) < np.linalg.norm(point(0) - point(2))

    def test_december_is_as_close_to_january_as_january_is_to_february(self):
        df = pd.DataFrame({"month": [12, 1, 2]})
        out = cyclic_encoding(df, {"month": 12})
        point = lambda i: out.loc[i, ["month_sin", "month_cos"]].to_numpy(dtype=float)
        assert np.linalg.norm(point(0) - point(1)) == pytest.approx(
            np.linalg.norm(point(1) - point(2))
        )


class TestDayOfMonthEncoding:
    def make_df(self, dates):
        local = pd.to_datetime(dates).tz_localize("Asia/Karachi")
        return pd.DataFrame({"datetime_local": local, "day_of_month": local.day})

    def test_first_day_of_every_month_is_the_start_of_the_cycle(self):
        out = cyclic_encoding_day_of_month(
            self.make_df(["2026-01-01", "2026-02-01", "2026-03-01"])
        )
        assert out["day_of_month_sin"].to_numpy() == pytest.approx(0.0)
        assert out["day_of_month_cos"].to_numpy() == pytest.approx(1.0)

    def test_uses_real_month_length(self):
        # 2026-02-15 is day 15 of a 28-day month: halfway through the cycle (angle = pi)
        out = cyclic_encoding_day_of_month(self.make_df(["2026-02-15"]))
        assert out["day_of_month_cos"].iloc[0] == pytest.approx(-1.0)
        # Last day of February vs last day of January: both are one step before the cycle ends
        out = cyclic_encoding_day_of_month(self.make_df(["2026-02-28", "2026-01-31"]))
        assert out["day_of_month_sin"].iloc[0] == pytest.approx(
            np.sin(2 * np.pi * 27 / 28)
        )
        assert out["day_of_month_sin"].iloc[1] == pytest.approx(
            np.sin(2 * np.pi * 30 / 31)
        )

    def test_removes_the_integer_column(self):
        out = cyclic_encoding_day_of_month(self.make_df(["2026-01-10"]))
        assert "day_of_month" not in out.columns
        assert {"day_of_month_sin", "day_of_month_cos"} <= set(out.columns)


# ----------------------------------------------------------------------------
# Train/test split
# ----------------------------------------------------------------------------
class TestSplitData:
    def make_df(self):
        times = pd.to_datetime(
            [
                "2025-06-23 23:00",  # before the training period
                "2025-06-24 00:00",  # first training row
                "2026-06-23 23:00",  # last training row
                "2026-06-24 00:00",  # first test row
                "2026-12-01 00:00",
            ],
            utc=True,
        )
        return pd.DataFrame(
            {
                "sensor_id": 1,
                "datetime_utc": times,
                "datetime_local": times.tz_convert("Asia/Karachi"),
                "seq": [0, 1, 2, 3, 4],  # row marker that survives the split
            }
        )

    def test_boundaries(self):
        train, test = split_data(self.make_df())
        assert train["seq"].tolist() == [1, 2]
        assert test["seq"].tolist() == [3, 4]

    def test_last_hour_of_june_23_is_in_train_not_test(self):
        train, test = split_data(self.make_df())
        assert 2 in train["seq"].tolist()
        assert 2 not in test["seq"].tolist()

    def test_no_row_is_in_both_sets(self):
        train, test = split_data(self.make_df())
        assert set(train["seq"]).isdisjoint(set(test["seq"]))

    def test_drops_both_datetime_columns_and_keeps_the_others(self):
        train, test = split_data(self.make_df())
        for part in (train, test):
            assert "datetime_utc" not in part.columns
            assert "datetime_local" not in part.columns
            assert {"sensor_id", "seq"} <= set(part.columns)

    def test_order_of_the_input_does_not_matter(self):
        shuffled = self.make_df().sample(frac=1, random_state=3)
        train, test = split_data(shuffled)
        assert train["seq"].tolist() == [1, 2]
        assert test["seq"].tolist() == [3, 4]

    def test_rows_with_the_same_timestamp_keep_their_input_order(self):
        # The cleaned data is sorted by sensor, so sensors stay in order within a timestamp
        t = pd.Timestamp("2026-01-01", tz="UTC")
        df = pd.DataFrame(
            {
                "sensor_id": [1, 2, 3],
                "datetime_utc": [t, t, t],
                "datetime_local": [t.tz_convert("Asia/Karachi")] * 3,
            }
        )
        train, _ = split_data(df)
        assert train["sensor_id"].tolist() == [1, 2, 3]

    def test_works_on_encoded_data_without_a_sensor_id_column(self):
        # After one-hot encoding there is no `sensor_id` column any more
        df = self.make_df().drop(columns=["sensor_id"])
        train, test = split_data(df)
        assert train["seq"].tolist() == [1, 2]
        assert test["seq"].tolist() == [3, 4]

    def test_does_not_change_the_input(self):
        df = self.make_df()
        split_data(df)
        assert "datetime_utc" in df.columns
        assert len(df) == 5

    def test_returns_exactly_two_sets(self):
        assert len(split_data(self.make_df())) == 2


# ----------------------------------------------------------------------------
# Whole pipeline
# ----------------------------------------------------------------------------
class TestPipeline:
    def test_other_target_is_removed_from_each_dataset(self, results):
        for name in ["data_1h", "train_1h", "test_1h", "enc_train_1h", "enc_test_1h"]:
            assert "pm25_target_1h" in results[name].columns
            assert "pm25_target_24h" not in results[name].columns
        for name in [
            "data_24h",
            "train_24h",
            "test_24h",
            "enc_train_24h",
            "enc_test_24h",
        ]:
            assert "pm25_target_24h" in results[name].columns
            assert "pm25_target_1h" not in results[name].columns

    def test_targets_have_no_missing_values(self, results):
        for name in ["train_1h", "test_1h", "enc_train_1h", "enc_test_1h"]:
            assert not results[name]["pm25_target_1h"].isna().any()
        for name in ["train_24h", "test_24h", "enc_train_24h", "enc_test_24h"]:
            assert not results[name]["pm25_target_24h"].isna().any()

    def test_row_counts(self, results):
        # Clean data: hours 24-167 for 2 sensors. 1h target is missing for the last hour,
        # the 24h target for the last 24 hours. The split date is hour 72 (2026-06-24 00:00).
        assert len(results["clean"]) == 2 * 144
        assert len(results["data_1h"]) == 2 * 143
        assert len(results["data_24h"]) == 2 * 120
        assert (len(results["train_1h"]), len(results["test_1h"])) == (2 * 48, 2 * 95)
        assert (len(results["train_24h"]), len(results["test_24h"])) == (2 * 48, 2 * 72)

    def test_every_row_goes_to_train_or_test(self, results):
        assert len(results["train_1h"]) + len(results["test_1h"]) == len(
            results["data_1h"]
        )
        assert len(results["train_24h"]) + len(results["test_24h"]) == len(
            results["data_24h"]
        )

    def test_test_set_comes_after_the_training_set(self, engineered):
        # Mark every row with its hour number, then check the split respects time
        marked = engineered.copy()
        marked["hour_number"] = (
            (marked["datetime_utc"] - START) / pd.Timedelta(hours=1)
        ).astype(int)
        out = run_preprocessing(marked)
        for task in ["1h", "24h"]:
            train, test = out[f"train_{task}"], out[f"test_{task}"]
            assert train["hour_number"].max() < test["hour_number"].min()

    def test_plain_datasets_keep_the_categorical_columns(self, results):
        for name in ["train_1h", "test_1h", "train_24h", "test_24h"]:
            for column in (
                NOMINAL_CATEGORIES + list(CYCLING_CATEGORIES) + ["day_of_month"]
            ):
                assert column in results[name].columns

    def test_encoded_datasets_have_no_original_categorical_columns(self, results):
        for name in ["enc_train_1h", "enc_test_1h", "enc_train_24h", "enc_test_24h"]:
            for column in (
                NOMINAL_CATEGORIES + list(CYCLING_CATEGORIES) + ["day_of_month"]
            ):
                assert column not in results[name].columns

    def test_encoded_datasets_have_the_expected_new_columns(self, results):
        expected = [
            "sensor_id_1",
            "sensor_id_2",
            "city_Lahore",
            "city_Karachi",
            "season_Summer",
            "month_sin",
            "month_cos",
            "hour_of_day_sin",
            "hour_of_day_cos",
            "day_of_month_sin",
            "day_of_month_cos",
        ]
        for name in ["enc_train_1h", "enc_test_1h", "enc_train_24h", "enc_test_24h"]:
            columns = results[name].columns
            for column in expected:
                assert column in columns, f"{name} is missing {column}"
            # The test data covers only a few weekdays, so only check that the group exists
            assert any(c.startswith("day_of_week_") for c in columns)

    def test_train_and_test_have_identical_columns(self, results):
        for task in ["1h", "24h"]:
            for prefix in ["", "enc_"]:
                train, test = (
                    results[f"{prefix}train_{task}"],
                    results[f"{prefix}test_{task}"],
                )
                assert list(train.columns) == list(test.columns)

    def test_no_missing_values_and_no_datetime_columns_in_final_data(self, results):
        for name in ["enc_train_1h", "enc_test_1h", "enc_train_24h", "enc_test_24h"]:
            df = results[name]
            assert not df.isna().any().any(), f"{name} has missing values"
            assert "datetime_utc" not in df.columns
            assert "datetime_local" not in df.columns

    def test_final_data_is_numeric_only(self, results):
        for name in ["enc_train_1h", "enc_test_1h", "enc_train_24h", "enc_test_24h"]:
            non_numeric = results[name].select_dtypes(exclude="number").columns.tolist()
            assert non_numeric == [], f"{name} has non-numeric columns: {non_numeric}"

    def test_encoded_and_plain_datasets_contain_the_same_rows(self, results):
        for task in ["1h", "24h"]:
            plain = results[f"train_{task}"]["pm25"].to_numpy()
            encoded = results[f"enc_train_{task}"]["pm25"].to_numpy()
            assert plain.tolist() == encoded.tolist()

    def test_works_when_the_input_is_read_from_a_csv_file(
        self, engineered, results, tmp_path
    ):
        # The main script reads the feature engineering output from a CSV file
        path = tmp_path / "final_features.csv"
        engineered.to_csv(path, index=False)
        loaded = pd.read_csv(path, parse_dates=["datetime_utc", "datetime_local"])
        out = run_preprocessing(loaded)
        for name in ["enc_train_1h", "enc_test_1h", "enc_train_24h", "enc_test_24h"]:
            pd.testing.assert_frame_equal(out[name], results[name], check_dtype=False)
