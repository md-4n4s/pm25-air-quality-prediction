from pathlib import Path

import numpy as np
import pandas as pd

# ==========================================
# 1. FILE PATHS
# ==========================================

PM25_FILE = Path("../../data/raw/pakistan_pm25_hourly_data.csv")
WEATHER_FOLDER = Path("../../data/raw/weather_data")

OUTPUT_FILE = Path("../../data/raw_merged/pakistan_pm25_weather_merged.csv")

# ==========================================
# 2. LOAD PM2.5 DATA
# ==========================================

print("Loading PM2.5 dataset...")

pm25 = pd.read_csv(PM25_FILE)

required_pm25 = ["location_id", "datetime_utc", "pm25"]

for col in required_pm25:
    if col not in pm25.columns:
        raise ValueError(f"Missing column in PM2.5 dataset: {col}")

pm25["location_id"] = pd.to_numeric(pm25["location_id"], errors="raise").astype("int64")

pm25["datetime_utc"] = pd.to_datetime(pm25["datetime_utc"], utc=True, errors="coerce")

if pm25["datetime_utc"].isna().any():
    raise ValueError("PM2.5 dataset contains invalid timestamps.")

print("PM2.5 rows:", len(pm25))
print("PM2.5 stations:", pm25["location_id"].nunique())

# ==========================================
# 3. LOAD WEATHER FILES
# ==========================================

print("\nLoading weather files...")

weather_files = list(WEATHER_FOLDER.glob("*.csv"))

if not weather_files:
    raise FileNotFoundError("No weather CSV files found.")

weather_frames = []

for file in weather_files:

    print("Reading:", file.name)

    # Extract location ID from filename
    location_id = int(file.name.split("_")[0])

    weather = pd.read_csv(file)

    # Identify timestamp column
    possible_time_columns = ["datetime", "date", "valid_time", "time"]

    time_col = next(
        (col for col in possible_time_columns if col in weather.columns), None
    )

    if time_col is None:
        raise ValueError(
            f"No recognized timestamp column in {file.name}. "
            f"Columns found: {list(weather.columns)}"
        )

    # Standardize timestamp
    weather = weather.rename(columns={time_col: "datetime_utc"})

    weather["datetime_utc"] = pd.to_datetime(
        weather["datetime_utc"], utc=True, errors="coerce"
    )

    if weather["datetime_utc"].isna().any():
        raise ValueError(f"Invalid timestamps in {file.name}")

    # Attach station ID
    weather["location_id"] = location_id

    weather_frames.append(weather)

# Combine all weather files
weather_all = pd.concat(weather_frames, ignore_index=True)

print("Weather rows:", len(weather_all))
print("Weather stations:", weather_all["location_id"].nunique())

# ==========================================
# 4. STANDARDIZE WEATHER COLUMN NAMES
# ==========================================

# ERA5 CSV headers may vary slightly.
# Inspect the actual headers if these mappings
# do not match your downloaded files.

column_mapping = {
    "t2m": "temperature",
    "d2m": "dewpoint",
    "u10": "wind_u",
    "v10": "wind_v",
    "tp": "precipitation",
    "blh": "boundary_layer_height",
}

weather_all = weather_all.rename(columns=column_mapping)

# ==========================================
# 5. CHECK REQUIRED WEATHER VARIABLES
# ==========================================

required_weather = [
    "location_id",
    "datetime_utc",
    "temperature",
    "dewpoint",
    "wind_u",
    "wind_v",
    "precipitation",
    "boundary_layer_height",
]

missing_columns = [col for col in required_weather if col not in weather_all.columns]

if missing_columns:
    raise ValueError(
        "Missing weather columns: "
        f"{missing_columns}. "
        "Check the actual ERA5 CSV headers."
    )

weather_all = weather_all[required_weather].copy()

# Convert weather variables to numeric
weather_variables = [
    "temperature",
    "dewpoint",
    "wind_u",
    "wind_v",
    "precipitation",
    "boundary_layer_height",
]

for col in weather_variables:
    weather_all[col] = pd.to_numeric(weather_all[col], errors="coerce")

# ==========================================
# 6. UNIT CONVERSIONS
# ==========================================

# ERA5 temperature is normally in Kelvin
# Convert to Celsius if values appear to be Kelvin.

if weather_all["temperature"].median() > 100:
    weather_all["temperature"] -= 273.15

if weather_all["dewpoint"].median() > 100:
    weather_all["dewpoint"] -= 273.15

# ERA5 total precipitation is normally in metres.
# Convert to millimetres if values are in metres.

if weather_all["precipitation"].max() <= 1:
    weather_all["precipitation"] *= 1000

# ==========================================
# 7. DERIVE WEATHER VARIABLES
# ==========================================

# Relative humidity from temperature and dewpoint

T = weather_all["temperature"]
Td = weather_all["dewpoint"]

weather_all["relative_humidity"] = (
    100 * np.exp((17.625 * Td / (243.04 + Td)) - (17.625 * T / (243.04 + T)))
).clip(0, 100)

# Wind speed from U and V components

weather_all["wind_speed"] = np.sqrt(
    weather_all["wind_u"] ** 2 + weather_all["wind_v"] ** 2
)

# ==========================================
# 8. CHECK DUPLICATE WEATHER RECORDS
# ==========================================

weather_duplicates = weather_all.duplicated(subset=["location_id", "datetime_utc"])

print("\nDuplicate weather records:", weather_duplicates.sum())

if weather_duplicates.any():
    raise ValueError(
        "Duplicate station-hour weather records found. " "Resolve them before merging."
    )

# ==========================================
# 9. MERGE DATASETS
# ==========================================

print("\nMerging datasets...")

merged = pd.merge(
    pm25,
    weather_all,
    on=["location_id", "datetime_utc"],
    how="left",
    validate="many_to_one",
    indicator=True,
)

# ==========================================
# 10. VALIDATION
# ==========================================

print("\n========== MERGE REPORT ==========")

print("Original PM2.5 rows:", len(pm25))
print("Final merged rows:", len(merged))

print("Matched PM2.5 rows:", (merged["_merge"] == "both").sum())

print("Unmatched PM2.5 rows:", (merged["_merge"] == "left_only").sum())

print("\nMissing values in weather columns:")

for col in weather_variables + ["relative_humidity", "wind_speed"]:
    print(f"{col}: {merged[col].isna().sum()}")

print("\nRows by station:")

print(merged.groupby("location_id")["pm25"].count())

# ==========================================
# 11. SAVE FINAL DATASET
# ==========================================

merged = merged.drop(columns=["_merge"])

merged.to_csv(OUTPUT_FILE, index=False)

print("\n===================================")
print("Dataset successfully saved!")
print("Output:", OUTPUT_FILE)
print("Rows:", len(merged))
print("Columns:", len(merged.columns))
print("===================================")
