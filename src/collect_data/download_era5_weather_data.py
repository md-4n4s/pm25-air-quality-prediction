import re
import time
from pathlib import Path

import cdsapi
import pandas as pd

# -----------------------------
# SETTINGS
# -----------------------------

INPUT_FILE = "data_information/openaq_selected_candidate_stations.csv"

OUTPUT_FOLDER = Path(__file__).resolve().parents[2] / "data" / "raw" / "weather_data"

START_DATE = "2025-06-24"
END_DATE = "2026-11-01"

DATASET = "reanalysis-era5-single-levels-timeseries"

VARIABLES = [
    "10m_u_component_of_wind",
    "10m_v_component_of_wind",
    "2m_dewpoint_temperature",
    "2m_temperature",
    "boundary_layer_height",
    "total_precipitation",
]

# -----------------------------
# LOAD STATIONS
# -----------------------------

stations = pd.read_csv(INPUT_FILE)

required_columns = ["location_id", "latitude", "longitude"]

missing_columns = [col for col in required_columns if col not in stations.columns]

if missing_columns:
    raise ValueError(f"Missing columns in input CSV: {missing_columns}")

stations = stations.drop_duplicates(subset=["location_id"])

if len(stations) != 15:
    raise ValueError(
        f"Expected 15 stations, found {len(stations)}. "
        "Check your selected-stations CSV."
    )

if stations[["latitude", "longitude"]].isnull().any().any():
    raise ValueError("Some stations have missing coordinates.")

# -----------------------------
# CREATE OUTPUT FOLDER
# -----------------------------

OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)

client = cdsapi.Client()

# -----------------------------
# DOWNLOAD WEATHER
# -----------------------------

for index, station in stations.iterrows():

    location_id = station["location_id"]
    latitude = float(station["latitude"])
    longitude = float(station["longitude"])

    station_name = str(station.get("station_name", "station"))

    safe_name = re.sub(r"[^A-Za-z0-9_-]+", "_", station_name).strip("_")

    filename = f"{location_id}_{safe_name}_weather.zip"

    output_path = OUTPUT_FOLDER / filename

    print(f"\n[{index + 1}/{len(stations)}] " f"Downloading {station_name}")

    if output_path.exists() and output_path.stat().st_size > 0:
        print("File already exists. Skipping.")
        continue

    request = {
        "variable": VARIABLES,
        "location": {"longitude": longitude, "latitude": latitude},
        "date": [f"{START_DATE}/{END_DATE}"],
        "data_format": "csv",
    }

    try:
        result = client.retrieve(DATASET, request)

        result.download(str(output_path))

        print(f"Saved: {output_path}")

    except cdsapi.api.APIError as error:
        print(f"Download failed for {station_name}: " f"{error}")

    # Small pause between requests
    time.sleep(2)

print("\nWeather download process finished.")
