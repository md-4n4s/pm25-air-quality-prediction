import pandas as pd

from src.preprocessing.data_cleaning import clean_data, drop_rows_by_missing, drop_cols
from src.preprocessing.encode_data import (
    cyclic_encoding,
    cyclic_encoding_day_of_month,
    one_hot_encoding,
)
from src.preprocessing.train_test_split import split_data


def main():
    df = pd.read_csv(
        "../data/features/final_features.csv",
        parse_dates=["datetime_utc", "datetime_local"],
    )

    nominal_categories = [
        "sensor_id",
        "city",
        "day_of_week",
        "season",
    ]

    cycling_categories = {
        "month": 12,
        "hour_of_day": 24,
    }

    df = clean_data(df)

    df.to_csv("../data/preprocessed/clean_data/clean_data.csv", index=False)

    predict_1h_data = drop_rows_by_missing(df, ["pm25_target_1h"])
    predict_1h_data = drop_cols(predict_1h_data, ["pm25_target_24h"])

    predict_24h_data = drop_rows_by_missing(df, ["pm25_target_24h"])
    predict_24h_data = drop_cols(predict_24h_data, ["pm25_target_1h"])

    p1d = predict_1h_data.copy()
    p24d = predict_24h_data.copy()

    train_1h, test_1h = split_data(predict_1h_data)
    train_24h, test_24h = split_data(predict_24h_data)

    train_1h.to_csv("../data/preprocessed/predict_1h_data/train_data.csv", index=False)
    test_1h.to_csv("../data/preprocessed/predict_1h_data/test_data.csv", index=False)

    train_24h.to_csv(
        "../data/preprocessed/predict_24h_data/train_data.csv", index=False
    )
    test_24h.to_csv("../data/preprocessed/predict_24h_data/test_data.csv", index=False)

    p1d = one_hot_encoding(p1d, nominal_categories)
    p1d = cyclic_encoding(p1d,cycling_categories)
    p1d = cyclic_encoding_day_of_month(p1d)
    p24d = one_hot_encoding(p24d, nominal_categories)
    p24d = cyclic_encoding(p24d,cycling_categories)
    p24d = cyclic_encoding_day_of_month(p24d)

    train_1h, test_1h = split_data(p1d)
    train_24h, test_24h = split_data(p24d)

    train_1h.to_csv(
        "../data/preprocessed/predict_1h_data/encoded/train_data.csv", index=False
    )
    test_1h.to_csv(
        "../data/preprocessed/predict_1h_data/encoded/test_data.csv", index=False
    )

    train_24h.to_csv(
        "../data/preprocessed/predict_24h_data/encoded/train_data.csv", index=False
    )
    test_24h.to_csv(
        "../data/preprocessed/predict_24h_data/encoded/test_data.csv", index=False
    )


if __name__ == "__main__":
    main()
