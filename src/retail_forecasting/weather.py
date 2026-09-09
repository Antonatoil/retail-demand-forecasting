from __future__ import annotations

import json
import time
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import pandas as pd


GEOCODING_URL = (
    "https://geocoding-api.open-meteo.com/v1/search"
)

ARCHIVE_URL = (
    "https://archive-api.open-meteo.com/v1/archive"
)


def _get_json(
    url: str,
    params: dict,
    retries: int = 3,
    timeout: int = 30,
) -> dict:

    request_url = (
        url
        + "?"
        + urlencode(
            params,
            doseq=True,
        )
    )

    last_error = None

    for attempt in range(
        1,
        retries + 1,
    ):

        try:

            request = Request(
                request_url,
                headers={
                    "User-Agent":
                    "retail-demand-forecasting/1.0"
                },
            )

            with urlopen(
                request,
                timeout=timeout,
            ) as response:

                return json.loads(
                    response
                    .read()
                    .decode("utf-8")
                )

        except Exception as exc:

            last_error = exc

            if attempt < retries:
                time.sleep(
                    attempt * 2
                )

    raise RuntimeError(
        f"API request failed after "
        f"{retries} attempts: {last_error}"
    )


def geocode_city(
    city: str,
    country_code: str = "EC",
) -> dict:

    payload = _get_json(
        GEOCODING_URL,
        {
            "name": city,
            "count": 10,
            "language": "en",
            "format": "json",
            "countryCode": country_code,
        },
    )

    results = payload.get(
        "results",
        [],
    )

    if not results:
        raise RuntimeError(
            f"Could not geocode city: {city}"
        )

    exact = [
        item
        for item in results
        if str(
            item.get(
                "name",
                "",
            )
        ).casefold()
        == city.casefold()
    ]

    location = (
        exact[0]
        if exact
        else results[0]
    )

    return {
        "resolved_name":
            location.get("name"),

        "latitude":
            float(location["latitude"]),

        "longitude":
            float(location["longitude"]),

        "timezone":
            location.get(
                "timezone",
                "auto",
            ),

        "country":
            location.get("country"),

        "country_code":
            location.get("country_code"),
    }


def fetch_historical_weather(
    latitude: float,
    longitude: float,
    start_date: str,
    end_date: str,
) -> pd.DataFrame:

    payload = _get_json(
        ARCHIVE_URL,
        {
            "latitude": latitude,
            "longitude": longitude,

            "start_date": start_date,
            "end_date": end_date,

            "daily": [
                "temperature_2m_mean",
                "temperature_2m_max",
                "temperature_2m_min",
                "precipitation_sum",
                "rain_sum",
            ],

            "timezone": "auto",
        },
    )

    daily = payload.get(
        "daily",
        {},
    )

    dates = daily.get(
        "time",
        [],
    )

    if not dates:
        raise RuntimeError(
            "Historical weather API "
            "returned no daily data"
        )

    size = len(dates)

    def values(
        name: str,
    ):
        return daily.get(
            name,
            [None] * size,
        )

    result = pd.DataFrame(
        {
            "date":
                pd.to_datetime(dates),

            "temperature_2m_mean":
                values(
                    "temperature_2m_mean"
                ),

            "temperature_2m_max":
                values(
                    "temperature_2m_max"
                ),

            "temperature_2m_min":
                values(
                    "temperature_2m_min"
                ),

            "precipitation_sum":
                values(
                    "precipitation_sum"
                ),

            "rain_sum":
                values(
                    "rain_sum"
                ),
        }
    )

    result[
        "temperature_range"
    ] = (
        result[
            "temperature_2m_max"
        ]
        -
        result[
            "temperature_2m_min"
        ]
    )

    result[
        "is_rain"
    ] = (
        result[
            "precipitation_sum"
        ]
        .fillna(0)
        .gt(0)
        .astype("int8")
    )

    return result
