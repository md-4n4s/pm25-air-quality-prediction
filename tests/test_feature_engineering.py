"""Tests for the feature engineering scripts.

Run from the project root:

    pytest tests/test_feature_engineering.py -v

All tests use small synthetic data, so they run in a few seconds and need no
real files. The data is hourly and starts on Tuesday 2025-06-24 00:00 UTC.
"""

import numpy as np
import pandas as pd
import pytest

from src.feature_engineering.lag_features import create_lag_feature
from src.feature_engineering.other_features import (
    create_city_feature,
    create_pm25_trend_feature,
    create_rain_indicator_feature,
    create_useful_features,
)
from src.feature_engineering.rolling_statistics_features import (
    create_rolling_statistics_features,
)
from src.feature_engineering.target_creation import create_target
from src.feature_engineering.temporal_features import (
    create_season_feature,
    create_temporal_features,
    create_weekend_indicator_feature,
)

START = pd.Timestamp("2025-06-24 00:00", tz="UTC")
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
EXPECTED_FINAL_COLUMNS = (
    [
        "sensor_id",
        "datetime_utc",
        "datetime_local",
        "pm25",
        "precipitation",
        "station_name",
        "month",
        "hour_of_day",
        "day_of_week",
        "day_of_month",
        "season",
        "weekend_indicator",
        "pm25_target_1h",
        "pm25_target_24h",
        "pm25_trend",
        "city",
        "rain_indicator",
    ]
    + LAG_COLUMNS
    + ROLLING_COLUMNS
)


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
def make_df(n_hours=48, sensors=(1, 2), pm25=None, station="Model Town"):
    """Build hourly data for each sensor.

    By default, sensor 1 has pm25 = 1000, 1001, 1002, ... and sensor 2 has
    2000, 2001, 2002, ..., so values from different sensors are easy to tell
    apart. Pass `pm25` (a list) to use the same values for every sensor.
    """
    frames = []
    for sensor in sensors:
        values = (
            np.arange(n_hours) + 1000 * sensor if pm25 is None else np.asarray(pm25)
        )
        n = len(values)
        frames.append(
            pd.DataFrame(
                {
                    "sensor_id": sensor,
                    "datetime_utc": pd.date_range(START, periods=n, freq="h"),
                    "pm25": values.astype(float),
                    "precipitation": 0.0,
                    "station_name": station,
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def with_local(df):
    """Add only `datetime_local`, so a test does not depend on other functions."""
    df = df.copy()
    df["datetime_local"] = df["datetime_utc"].dt.tz_convert("Asia/Karachi")
    return df


def drop_hours(df, sensor, hours):
    """Remove the given hours (0 = START) of one sensor to create data gaps."""
    times = [START + pd.Timedelta(hours=h) for h in hours]
    remove = (df["sensor_id"] == sensor) & df["datetime_utc"].isin(times)
    return df[~remove].reset_index(drop=True)


def at(df, sensor, hour, column):
    """Value of `column` for one sensor at START + `hour` hours."""
    row = df[
        (df["sensor_id"] == sensor)
        & (df["datetime_utc"] == START + pd.Timedelta(hours=hour))
    ]
    assert len(row) == 1, f"expected exactly one row for sensor {sensor} at hour {hour}"
    return row[column].iloc[0]


def sensor_rows(df, sensor):
    return (
        df[df["sensor_id"] == sensor]
        .sort_values("datetime_local")
        .reset_index(drop=True)
    )


def run_pipeline(df):
    """Same order as main(). Keep this in sync with your main script."""
    df = create_temporal_features(df)
    df = create_target(df)
    df = create_lag_feature(df, LAG_HOURS)
    df = create_rolling_statistics_features(df)
    df = create_useful_features(df)
    return df


# ----------------------------------------------------------------------------
# Temporal features
# ----------------------------------------------------------------------------
class TestTemporalFeatures:
    def test_uses_pakistan_local_time(self):
        # 18:59 UTC is 23:59 local; 19:00 UTC is already midnight of the next day locally
        df = pd.DataFrame(
            {
                "datetime_utc": pd.to_datetime(
                    ["2025-06-24 18:59", "2025-06-24 19:00"], utc=True
                )
            }
        )
        df = create_temporal_features(df)
        assert df["hour_of_day"].tolist() == [23, 0]
        assert df["day_of_month"].tolist() == [24, 25]
        assert df["day_of_week"].tolist() == ["Tuesday", "Wednesday"]

    def test_month_changes_at_local_midnight(self):
        df = pd.DataFrame(
            {"datetime_utc": pd.to_datetime(["2025-12-31 19:00"], utc=True)}
        )
        df = create_temporal_features(df)
        assert df["month"].iloc[0] == 1
        assert df["day_of_month"].iloc[0] == 1

    def test_local_column_has_karachi_timezone(self):
        df = pd.DataFrame(
            {"datetime_utc": pd.to_datetime(["2025-06-24 00:00"], utc=True)}
        )
        df = create_temporal_features(df)
        assert str(df["datetime_local"].dt.tz) == "Asia/Karachi"

    def test_keeps_datetime_columns_for_later_steps(self):
        # Targets, lags, rolling and trend all need these columns
        df = pd.DataFrame(
            {"datetime_utc": pd.to_datetime(["2025-06-24 00:00"], utc=True)}
        )
        df = create_temporal_features(df)
        assert "datetime_utc" in df.columns
        assert "datetime_local" in df.columns

    def test_modifies_the_original_dataframe(self):
        df = pd.DataFrame(
            {"datetime_utc": pd.to_datetime(["2025-06-24 00:00"], utc=True)}
        )
        create_temporal_features(df)  # result not assigned on purpose
        assert "month" in df.columns

    @pytest.mark.parametrize(
        "month, season",
        [
            (12, "Winter"),
            (1, "Winter"),
            (2, "Winter"),
            (3, "Spring"),
            (4, "Spring"),
            (5, "Summer"),
            (6, "Summer"),
            (7, "Summer"),
            (8, "Summer"),
            (9, "Autumn"),
            (10, "Autumn"),
            (11, "Autumn"),
        ],
    )
    def test_season_grouping(self, month, season):
        df = pd.DataFrame({"month": [month]})
        assert create_season_feature(df)["season"].iloc[0] == season

    def test_weekend_indicator(self):
        # 2025-06-23 is a Monday; 12:00 UTC is 17:00 local, the same date
        times = pd.date_range("2025-06-23 12:00", periods=7, freq="D", tz="UTC")
        df = create_temporal_features(pd.DataFrame({"datetime_utc": times}))
        df = create_weekend_indicator_feature(df)
        assert df["day_of_week"].tolist() == [
            "Monday",
            "Tuesday",
            "Wednesday",
            "Thursday",
            "Friday",
            "Saturday",
            "Sunday",
        ]
        assert df["weekend_indicator"].tolist() == [0, 0, 0, 0, 0, 1, 1]


# ----------------------------------------------------------------------------
# Targets
# ----------------------------------------------------------------------------
class TestTargets:
    def test_1h_target_is_next_hours_value(self):
        df = create_target(with_local(make_df()))
        for sensor in (1, 2):
            s = sensor_rows(df, sensor)
            assert s["pm25_target_1h"].iloc[:-1].tolist() == s["pm25"].iloc[1:].tolist()
            assert pd.isna(s["pm25_target_1h"].iloc[-1])

    def test_24h_target_is_value_24_hours_later(self):
        df = create_target(with_local(make_df(n_hours=60)))
        for sensor in (1, 2):
            s = sensor_rows(df, sensor)
            assert (
                s["pm25_target_24h"].iloc[:-24].tolist() == s["pm25"].iloc[24:].tolist()
            )
            assert s["pm25_target_24h"].iloc[-24:].isna().all()

    def test_missing_hour_gives_missing_target_not_a_shifted_value(self):
        df = drop_hours(make_df(), sensor=1, hours=[5])
        df = create_target(with_local(df))
        assert pd.isna(at(df, 1, 4, "pm25_target_1h"))  # hour 5 does not exist
        assert at(df, 1, 3, "pm25_target_1h") == 1004.0  # unaffected rows stay correct
        assert at(df, 1, 6, "pm25_target_1h") == 1007.0

    def test_missing_hour_affects_24h_target_of_the_matching_row_only(self):
        df = drop_hours(make_df(n_hours=60), sensor=1, hours=[30])
        df = create_target(with_local(df))
        assert pd.isna(at(df, 1, 6, "pm25_target_24h"))  # needs hour 30
        assert at(df, 1, 7, "pm25_target_24h") == 1031.0

    def test_does_not_change_row_count_and_sorts_data(self):
        raw = make_df()
        df = create_target(
            with_local(raw.sample(frac=1, random_state=0))
        )  # shuffled input
        assert len(df) == len(raw)
        assert df.equals(
            df.sort_values(["sensor_id", "datetime_local"]).reset_index(drop=True)
        )


# ----------------------------------------------------------------------------
# Lag features
# ----------------------------------------------------------------------------
class TestLagFeatures:
    @pytest.mark.parametrize("hours", LAG_HOURS)
    def test_lag_value_and_start_of_series(self, hours):
        df = create_lag_feature(with_local(make_df()), LAG_HOURS)
        column = f"pm25_lag_{hours}h"
        for sensor in (1, 2):  # sensor 2 also checks no values leak across sensors
            s = sensor_rows(df, sensor)
            assert s[column].iloc[:hours].isna().all()
            assert s[column].iloc[hours:].tolist() == s["pm25"].iloc[:-hours].tolist()

    def test_creates_only_the_requested_columns(self):
        df = create_lag_feature(with_local(make_df()), [1, 24])
        assert "pm25_lag_1h" in df.columns
        assert "pm25_lag_24h" in df.columns
        assert "pm25_lag_2h" not in df.columns

    def test_missing_hour_gives_missing_lag(self):
        df = drop_hours(make_df(), sensor=1, hours=[10])
        df = create_lag_feature(with_local(df), LAG_HOURS)
        assert pd.isna(at(df, 1, 11, "pm25_lag_1h"))  # needs hour 10
        assert pd.isna(at(df, 1, 12, "pm25_lag_2h"))  # needs hour 10
        assert at(df, 1, 12, "pm25_lag_1h") == 1011.0  # unaffected

    def test_does_not_change_row_count(self):
        raw = make_df()
        assert len(create_lag_feature(with_local(raw), LAG_HOURS)) == len(raw)


# ----------------------------------------------------------------------------
# Rolling statistics
# ----------------------------------------------------------------------------
class TestRollingStatistics:
    def test_creates_all_seven_columns(self):
        df = create_rolling_statistics_features(with_local(make_df()))
        for column in ROLLING_COLUMNS:
            assert column in df.columns

    def test_current_value_is_not_included_in_the_window(self):
        values = [10.0] * 60
        values[30] = 1000.0  # spike at hour 30
        df = create_rolling_statistics_features(
            with_local(make_df(pm25=values, sensors=(1,)))
        )
        assert at(df, 1, 30, "pm25_roll_mean_3h") == 10.0  # spike itself excluded
        assert at(df, 1, 31, "pm25_roll_mean_3h") == pytest.approx((10 + 10 + 1000) / 3)

    def test_window_values(self):
        df = create_rolling_statistics_features(with_local(make_df()))
        # Sensor 1 has pm25 = 1000 + hour. At hour 24 the 24h window holds hours 0-23.
        assert at(df, 1, 10, "pm25_roll_mean_3h") == pytest.approx(
            1008.0
        )  # hours 7, 8, 9
        assert at(df, 1, 24, "pm25_roll_mean_24h") == pytest.approx(1011.5)
        assert at(df, 1, 24, "pm25_roll_max_24h") == 1023.0
        assert at(df, 1, 24, "pm25_roll_min_24h") == 1000.0
        assert at(df, 1, 24, "pm25_roll_std_24h") == pytest.approx(
            np.std(np.arange(24), ddof=1)
        )

    @pytest.mark.parametrize(
        "columns, last_missing_hour",
        [
            (["pm25_roll_mean_3h"], 0),  # needs 1 reading
            (["pm25_roll_mean_6h"], 2),  # needs 3 readings
            (["pm25_roll_mean_12h"], 5),  # needs 6 readings
            (
                [
                    "pm25_roll_mean_24h",
                    "pm25_roll_std_24h",
                    "pm25_roll_max_24h",
                    "pm25_roll_min_24h",
                ],
                11,  # needs 12 readings
            ),
        ],
    )
    def test_minimum_readings_rule(self, columns, last_missing_hour):
        df = create_rolling_statistics_features(with_local(make_df()))
        for column in columns:
            assert pd.isna(at(df, 1, last_missing_hour, column))
            assert not pd.isna(at(df, 1, last_missing_hour + 1, column))

    def test_windows_follow_time_not_row_count(self):
        # Sensor 1 has readings at hour 0 and hours 15 onwards (hours 1-14 are missing).
        df = drop_hours(make_df(n_hours=60), sensor=1, hours=range(1, 15))
        df = create_rolling_statistics_features(with_local(df))
        # Hour 26: window holds hours 2-25, so readings 15-25 = 11 readings -> not enough
        assert pd.isna(at(df, 1, 26, "pm25_roll_mean_24h"))
        # Hour 27: window holds hours 3-26, so readings 15-26 = 12 readings -> enough
        assert not pd.isna(at(df, 1, 27, "pm25_roll_mean_24h"))

    def test_sensors_are_calculated_separately(self):
        df = create_rolling_statistics_features(with_local(make_df()))
        assert pd.isna(
            at(df, 2, 0, "pm25_roll_mean_3h")
        )  # no history, despite sensor 1 data
        assert at(df, 2, 24, "pm25_roll_max_24h") == 2023.0
        assert at(df, 2, 24, "pm25_roll_min_24h") == 2000.0


# ----------------------------------------------------------------------------
# City, trend and rain features
# ----------------------------------------------------------------------------
STATION_TO_CITY = {
    "Learning Alliance Intl. DHA": "Lahore",
    "Model Town": "Lahore",
    "Gulberg III": "Lahore",
    "Rawalpindi Women University": "Islamabad/Rawalpindi",
    "WASA Head Office 1": "Islamabad/Rawalpindi",
    "E11/4 Sector Islamabad": "Islamabad/Rawalpindi",
    "Abasyn University": "Peshawar",
    "IMSciences Institute Peshwar": "Peshawar",
    "WWF Office ": "Peshawar",  # note the trailing space in the raw data
    "University of Balochistan": "Quetta",
    "G3 Engineering Consultancy, Quetta": "Quetta",
    "Helping hand Balochestan": "Quetta",
    "Urban Resource Center": "Karachi",
    "Zafar Memon DHA": "Karachi",
    "Asif Gulistan-e-Johar": "Karachi",
}


class TestCityFeature:
    def test_every_station_maps_to_the_right_city(self):
        df = pd.DataFrame({"station_name": list(STATION_TO_CITY)})
        df = create_city_feature(df)
        assert dict(zip(df["station_name"], df["city"])) == STATION_TO_CITY

    def test_five_cities_with_three_stations_each(self):
        df = create_city_feature(pd.DataFrame({"station_name": list(STATION_TO_CITY)}))
        counts = df["city"].value_counts()
        assert len(counts) == 5
        assert (counts == 3).all()

    def test_unknown_station_gives_missing_city(self):
        df = create_city_feature(pd.DataFrame({"station_name": ["Unknown Station"]}))
        assert pd.isna(df["city"].iloc[0])

    def test_station_name_without_trailing_space_is_not_matched(self):
        # Documents current behaviour: the mapping needs the exact raw name
        df = create_city_feature(pd.DataFrame({"station_name": ["WWF Office"]}))
        assert pd.isna(df["city"].iloc[0])


class TestTrendFeature:
    def test_up_down_and_equal(self):
        values = [10, 20, 30, 15, 40, 30, 15, 15]
        df = create_pm25_trend_feature(with_local(make_df(sensors=(1,), pm25=values)))
        # hour 3: 15 > 10 -> 1 | hour 4: 40 > 20 -> 1 | hour 5: 30 == 30 -> 0
        # hour 6: 15 == 15 -> 0 | hour 7: 15 < 40 -> 0
        expected = [np.nan, np.nan, np.nan, 1, 1, 0, 0, 0]
        np.testing.assert_array_equal(df["pm25_trend"].to_numpy(), np.array(expected))

    def test_missing_earlier_value_gives_missing_trend(self):
        df = drop_hours(
            make_df(sensors=(1,), pm25=list(range(10))), sensor=1, hours=[1]
        )
        df = create_pm25_trend_feature(with_local(df))
        assert pd.isna(at(df, 1, 4, "pm25_trend"))  # needs hour 1
        assert not pd.isna(at(df, 1, 5, "pm25_trend"))

    def test_temporary_column_is_removed(self):
        df = create_pm25_trend_feature(with_local(make_df()))
        assert "pm25_previous_3h" not in df.columns

    def test_sensors_are_calculated_separately(self):
        df = create_pm25_trend_feature(with_local(make_df()))
        assert pd.isna(at(df, 2, 2, "pm25_trend"))  # no history for sensor 2 yet


class TestRainIndicator:
    def test_threshold_is_above_0_1_mm(self):
        df = pd.DataFrame({"precipitation": [0.0, 0.05, 0.1, 0.1001, 1.0, 13.82]})
        df = create_rain_indicator_feature(df)
        assert df["rain_indicator"].tolist() == [0, 0, 0, 1, 1, 1]

    def test_is_integer(self):
        df = create_rain_indicator_feature(pd.DataFrame({"precipitation": [0.0, 5.0]}))
        assert pd.api.types.is_integer_dtype(df["rain_indicator"])


# ----------------------------------------------------------------------------
# Whole pipeline
# ----------------------------------------------------------------------------
class TestPipeline:
    def test_runs_in_the_same_order_as_main_and_keeps_all_rows(self):
        raw = make_df(n_hours=60)
        df = run_pipeline(raw.copy())
        assert len(df) == len(raw)
        for column in EXPECTED_FINAL_COLUMNS:
            assert column in df.columns, f"missing column: {column}"

    def test_no_duplicate_sensor_timestamps(self):
        df = run_pipeline(make_df(n_hours=60))
        assert not df.duplicated(["sensor_id", "datetime_utc"]).any()

    def test_features_without_gaps_have_no_missing_values(self):
        df = run_pipeline(make_df(n_hours=60))
        complete = [
            "month",
            "hour_of_day",
            "day_of_week",
            "day_of_month",
            "season",
            "weekend_indicator",
            "city",
            "rain_indicator",
            "datetime_local",
        ]
        assert not df[complete].isna().any().any()

    def test_past_features_do_not_use_future_values(self):
        # Change the last PM2.5 value of every sensor. Lag and rolling features must
        # stay identical for every row, and the trend for every row except the changed one.
        base = make_df(n_hours=60)
        changed = base.copy()
        last_rows = changed.groupby("sensor_id")["datetime_utc"].idxmax()
        changed.loc[last_rows, "pm25"] += 10_000

        a, b = run_pipeline(base), run_pipeline(changed)

        past_columns = LAG_COLUMNS + ROLLING_COLUMNS
        pd.testing.assert_frame_equal(a[past_columns], b[past_columns])

        not_last = ~a.index.isin(a.groupby("sensor_id").tail(1).index)
        assert a.loc[not_last, "pm25_trend"].equals(b.loc[not_last, "pm25_trend"])
