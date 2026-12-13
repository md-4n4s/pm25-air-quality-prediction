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

if not API_KEY:
    raise ValueError("OPENAQ_API_KEY not found in .env file.")

HEADERS = {"X-API-Key": API_KEY}


def get_data(endpoint, params=None):
    """Send a request to OpenAQ and return its JSON response."""
    url = f"{BASE_URL}{endpoint}"

    response = requests.get(url, headers=HEADERS, params=params, timeout=60)

    response.raise_for_status()
    return response.json()


# 1. Retrieve all Pakistani monitoring locations
print("Retrieving Pakistani monitoring stations...")

locations = []
page = 1

while True:
    data = get_data("/locations", params={"iso": "PK", "limit": 1000, "page": page})

    results = data.get("results", [])
    locations.extend(results)

    print(f"Page {page}: {len(results)} locations")

    if len(results) < 1000:
        break

    page += 1

print(f"\nTotal locations retrieved: {len(locations)}")


# 2. Identify PM2.5 sensors and build inventory
inventory = []

for i, location in enumerate(locations, start=1):

    location_id = location.get("id")
    location_name = location.get("name")
    city = location.get("locality")

    coordinates = location.get("coordinates") or {}

    latitude = coordinates.get("latitude")
    longitude = coordinates.get("longitude")

    sensors = location.get("sensors", [])

    pm25_sensors = []

    for sensor in sensors:
        parameter = sensor.get("parameter") or {}
        parameter_name = parameter.get("name", "").lower().replace(".", "")

        if parameter_name in ["pm25", "pm2_5"]:
            pm25_sensors.append(sensor)

    # Keep stations without PM2.5 too, for the full inventory
    if not pm25_sensors:
        inventory.append(
            {
                "location_id": location_id,
                "station_name": location_name,
                "city": city,
                "latitude": latitude,
                "longitude": longitude,
                "pm25_available": False,
                "sensor_id": None,
                "first_measurement_utc": None,
                "last_measurement_utc": None,
                "expected_interval": None,
                "percent_coverage": None,
            }
        )

    # 3. Retrieve detailed information for each PM2.5 sensor
    for sensor in pm25_sensors:

        sensor_id = sensor.get("id")

        try:
            detail_data = get_data(f"/sensors/{sensor_id}")
            details = detail_data["results"][0]

            coverage = details.get("coverage") or {}
            first = details.get("datetimeFirst") or {}
            last = details.get("datetimeLast") or {}

            inventory.append(
                {
                    "location_id": location_id,
                    "station_name": location_name,
                    "city": city,
                    "latitude": latitude,
                    "longitude": longitude,
                    "pm25_available": True,
                    "sensor_id": sensor_id,
                    "first_measurement_utc": first.get("utc"),
                    "last_measurement_utc": last.get("utc"),
                    "expected_interval": coverage.get("expectedInterval"),
                    "percent_coverage": coverage.get("percentCoverage"),
                }
            )

            time.sleep(0.1)

        except requests.RequestException as error:
            print(f"Sensor {sensor_id} could not be retrieved: {error}")

        except (KeyError, IndexError, TypeError) as error:
            print(f"Unexpected sensor response for {sensor_id}: {error}")


# 4. Save inventory
df = pd.DataFrame(inventory)

df.to_csv("data_information/pakistan_openaq_station_inventory.csv", index=False)

print("\nInventory completed!")
print(f"Total inventory records: {len(df)}")
print("Stations with PM2.5:", df.loc[df["pm25_available"], "location_id"].nunique())

print("\nCities found:")
print(df.loc[df["pm25_available"], "city"].value_counts())

print("\nSaved: pakistan_openaq_station_inventory.csv")
