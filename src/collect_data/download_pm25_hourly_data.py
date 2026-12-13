import os
import time
from pathlib import Path

import pandas as pd
import requests
from dotenv import load_dotenv

BASE_URL = "https://api.openaq.org/v3"
env_path = Path(__file__).resolve().parents[2] / ".env"

load_dotenv(env_path)

API_KEY = os.getenv("OPENAQ_API_KEY")

START_DATE = "2025-06-24T00:00:00Z"
END_DATE = "2026-11-02T00:00:00Z"

# Load the 15 selected stations
stations = pd.read_csv("data_information/openaq_selected_candidate_stations.csv")

headers = {"X-API-Key": API_KEY}

all_data = []

for _, station in stations.iterrows():

    sensor_id = int(station["sensor_id"])

    print(f"Downloading sensor {sensor_id}...")

    page = 1

    while True:

        url = f"{BASE_URL}/sensors/{sensor_id}/hours"

        params = {
            "datetime_from": START_DATE,
            "datetime_to": END_DATE,
            "limit": 1000,
            "page": page,
        }

        response = None

        for attempt in range(3):
            try:
                response = requests.get(url, headers=headers, params=params, timeout=60)

                response.raise_for_status()
                break

            except requests.RequestException as error:
                if attempt == 2:
                    print(f"Sensor {sensor_id}, page {page} failed: {error}")
                    break

                time.sleep(2**attempt)

        if response is None or not response.ok:
            break

        results = response.json().get("results", [])

        if not results:
            break

        for item in results:

            period = item.get("period", {})
            dt = period.get("datetimeFrom", {})

            all_data.append(
                {
                    "sensor_id": sensor_id,
                    "location_id": station["location_id"],
                    "station_name": station.get("station_name"),
                    "city": station.get("city"),
                    "datetime_utc": dt.get("utc"),
                    "pm25": item.get("value"),
                    "unit": item.get("parameter", {}).get("units"),
                }
            )

        page += 1

    print(f"Finished sensor {sensor_id}")

# Combine all sensor observations
df = pd.DataFrame(all_data)

if not df.empty:
    df = df.drop_duplicates(subset=["sensor_id", "datetime_utc"])
    df = df.sort_values(["sensor_id", "datetime_utc"])

# Save the dataset
df.to_csv("../../data/raw/pakistan_pm25_hourly_data.csv", index=False)

print("\nDownload completed.")
print("Total observations:", len(df))
print("Sensors downloaded:", df["sensor_id"].nunique())
print("Saved as pakistan_pm25_hourly_data.csv")
