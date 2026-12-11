from pathlib import Path

import pandas as pd

# Change these paths to your actual file locations
pm25_file = Path(r"..\..\data\raw\pakistan_pm25_hourly_data.csv")
weather_folder = Path(r"..\..\data\raw\weather_data")
merged_file = Path(r"..\..\data\raw_merged\pakistan_pm25_weather_merged.csv")


def inspect_file(path):
    df = pd.read_csv(path)

    print(f"\nFILE: {path.name}")
    print("Rows:", len(df))
    print("Columns:", len(df.columns))

    if "sensor_id" in df.columns:
        print("Unique sensors:", df["sensor_id"].nunique())
        print("Sensor IDs:", df["sensor_id"].dropna().unique())

    if "location_id" in df.columns:
        print("Unique locations:", df["location_id"].nunique())

    return df


# 1. Original PM2.5 data
pm25 = inspect_file(pm25_file)

# 2. All weather files
print("\n========== WEATHER FILES ==========")

for file in sorted(weather_folder.glob("*.csv")):
    weather = pd.read_csv(file)
    print(file.name, "| Rows:", len(weather), "| Columns:", len(weather.columns))

# 3. Final merged dataset
merged = inspect_file(merged_file)

# 4. Compare sensor IDs
print("\n========== SENSOR COMPARISON ==========")

print("PM2.5 sensor IDs:")
print(sorted(pm25["sensor_id"].dropna().unique()))

print("\nMerged sensor IDs:")
print(sorted(merged["sensor_id"].dropna().unique()))

print("\nSensors missing from merged dataset:")
print(
    set(pm25["sensor_id"].dropna().unique())
    - set(merged["sensor_id"].dropna().unique())
)

# 5. Compare row counts
print("\n========== ROW COMPARISON ==========")
print("Original PM2.5 rows:", len(pm25))
print("Merged rows:", len(merged))
