"""
NWS API client for Part 1 of the Weather Intelligence homework.

Supported location forms:
    "Chicago, IL"
    "41.8781,-87.6298"
    {"name": "Chicago, IL", "lat": 41.8781, "lon": -87.6298}
    [41.8781, -87.6298]

NWS itself does not geocode city names, so city/state strings are resolved
with the public Nominatim endpoint. Coordinate inputs skip geocoding entirely.
"""

from __future__ import annotations

import hashlib
import os
import re
import time
from typing import Any

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

NWS_BASE_URL = os.environ.get("NWS_API_BASE_URL", "https://api.weather.gov")
GEOCODER_URL = os.environ.get(
    "WEATHER_GEOCODER_URL", "https://nominatim.openstreetmap.org/search"
)
DEFAULT_TIMEOUT = int(os.environ.get("WEATHER_HTTP_TIMEOUT", "30"))
DEFAULT_USER_AGENT = os.environ.get(
    "WEATHER_USER_AGENT",
    "weather-intelligence-homework/1.0 (educational-use)",
)

_COORDINATE_RE = re.compile(
    r"^\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*$"
)


class WeatherClient:
    def __init__(
        self,
        base_url: str = NWS_BASE_URL,
        timeout: int = DEFAULT_TIMEOUT,
        user_agent: str = DEFAULT_USER_AGENT,
    ):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.user_agent = user_agent
        self._geocode_cache: dict[str, tuple[float, float]] = {}
        self._last_geocode_request = 0.0

        retry = Retry(
            total=4,
            connect=4,
            read=4,
            backoff_factor=0.75,
            status_forcelist=(429, 500, 502, 503, 504),
            allowed_methods=frozenset({"GET"}),
            respect_retry_after_header=True,
        )

        self._session = requests.Session()
        self._session.mount("https://", HTTPAdapter(max_retries=retry))
        self._session.headers.update(
            {
                "User-Agent": self.user_agent,
                "Accept": "application/geo+json",
            }
        )

    def _get(self, path_or_url: str, params: dict[str, Any] | None = None) -> dict:
        url = (
            path_or_url
            if path_or_url.startswith("http")
            else f"{self.base_url}{path_or_url}"
        )
        response = self._session.get(url, params=params, timeout=self.timeout)
        response.raise_for_status()
        return response.json()

    def _geocode_city(self, location: str) -> tuple[float, float]:
        cache_key = location.strip().lower()
        if cache_key in self._geocode_cache:
            return self._geocode_cache[cache_key]

        # Public Nominatim policy: keep requests no faster than 1 request/second.
        elapsed = time.monotonic() - self._last_geocode_request
        if elapsed < 1.0:
            time.sleep(1.0 - elapsed)

        response = self._session.get(
            GEOCODER_URL,
            params={
                "q": location,
                "format": "jsonv2",
                "limit": 1,
                "countrycodes": "us",
            },
            headers={"User-Agent": self.user_agent, "Accept": "application/json"},
            timeout=self.timeout,
        )
        self._last_geocode_request = time.monotonic()
        response.raise_for_status()
        results = response.json()

        if not results:
            raise ValueError(f"Could not geocode location: {location!r}")

        result = (float(results[0]["lat"]), float(results[0]["lon"]))
        self._geocode_cache[cache_key] = result
        return result

    def _parse_location(self, location: Any) -> tuple[str, float, float]:
        if isinstance(location, dict):
            lat = location.get("lat")
            lon = location.get("lon")
            if lat is None or lon is None:
                raise ValueError("Location dictionaries require 'lat' and 'lon'")
            name = location.get("name") or location.get("location") or f"{lat},{lon}"
            return str(name), float(lat), float(lon)

        if isinstance(location, (list, tuple)) and len(location) == 2:
            lat = float(location[0])
            lon = float(location[1])
            return f"{lat},{lon}", lat, lon

        if not isinstance(location, str):
            raise ValueError(f"Unsupported location value: {location!r}")

        location = location.strip()
        if not location:
            raise ValueError("Location cannot be empty")

        match = _COORDINATE_RE.match(location)
        if match:
            return location, float(match.group(1)), float(match.group(2))

        lat, lon = self._geocode_city(location)
        return location, lat, lon

    def resolve_location(self, location: Any) -> dict:
        name, latitude, longitude = self._parse_location(location)

        # NWS /points expects no more than four decimal places.
        latitude = round(latitude, 4)
        longitude = round(longitude, 4)

        point_data = self._get(f"/points/{latitude},{longitude}")
        properties = point_data.get("properties") or {}
        forecast_url = properties.get("forecast")

        if not forecast_url:
            raise ValueError(f"No NWS forecast grid found for {name!r}")

        return {
            "location": name,
            "latitude": latitude,
            "longitude": longitude,
            "grid_id": properties.get("gridId"),
            "grid_x": properties.get("gridX"),
            "grid_y": properties.get("gridY"),
            "forecast_url": forecast_url,
            "forecast_hourly_url": properties.get("forecastHourly"),
            "forecast_grid_data_url": properties.get("forecastGridData"),
        }

    def _fetch_alert_documents(self, resolved: dict) -> list[dict]:
        lat = resolved["latitude"]
        lon = resolved["longitude"]
        data = self._get("/alerts/active", params={"point": f"{lat},{lon}"})
        documents: list[dict] = []

        for feature in data.get("features", []):
            properties = feature.get("properties") or {}
            description = (properties.get("description") or "").strip()
            instruction = (properties.get("instruction") or "").strip()

            parts = []
            if description:
                parts.append(description)
            if instruction:
                parts.append(f"Instructions:\n{instruction}")
            narrative_text = "\n\n".join(parts).strip()
            if not narrative_text:
                continue

            alert_id = feature.get("id") or properties.get("id")
            if not alert_id:
                stable = "|".join(
                    [
                        resolved["location"],
                        str(properties.get("event")),
                        str(properties.get("effective")),
                        str(properties.get("headline")),
                    ]
                )
                alert_id = "alert:" + hashlib.sha256(stable.encode()).hexdigest()

            documents.append(
                {
                    "id": str(alert_id),
                    "location": resolved["location"],
                    "latitude": lat,
                    "longitude": lon,
                    "source_type": "alert",
                    "headline": (
                        properties.get("headline")
                        or properties.get("event")
                        or "Weather Alert"
                    ),
                    "narrative_text": narrative_text,
                    "issued_at": (
                        properties.get("sent")
                        or properties.get("onset")
                        or properties.get("effective")
                    ),
                    "effective_at": properties.get("effective") or properties.get("onset"),
                    "expires_at": properties.get("expires") or properties.get("ends"),
                    "payload": feature,
                }
            )

        return documents

    def _fetch_forecast_documents(self, resolved: dict) -> list[dict]:
        data = self._get(resolved["forecast_url"])
        properties = data.get("properties") or {}
        forecast_updated = properties.get("updated") or properties.get("generatedAt")
        documents: list[dict] = []

        for period in properties.get("periods") or []:
            narrative_text = (
                period.get("detailedForecast") or period.get("shortForecast") or ""
            ).strip()
            if not narrative_text:
                continue

            period_name = period.get("name") or "Forecast"
            short_forecast = (period.get("shortForecast") or "").strip()
            headline = (
                f"{period_name}: {short_forecast}" if short_forecast else period_name
            )

            # Do not hash narrative_text. If NWS updates the text for the same period,
            # a later sync should update the same raw document.
            stable = "|".join(
                [
                    resolved["location"].lower(),
                    str(resolved["grid_id"]),
                    str(resolved["grid_x"]),
                    str(resolved["grid_y"]),
                    str(period.get("number")),
                    str(period.get("startTime")),
                ]
            )
            document_id = "forecast:" + hashlib.sha256(stable.encode()).hexdigest()

            documents.append(
                {
                    "id": document_id,
                    "location": resolved["location"],
                    "latitude": resolved["latitude"],
                    "longitude": resolved["longitude"],
                    "source_type": "forecast",
                    "headline": headline,
                    "narrative_text": narrative_text,
                    "issued_at": forecast_updated,
                    "effective_at": period.get("startTime"),
                    "expires_at": period.get("endTime"),
                    "payload": {
                        "period": period,
                        "forecast_updated": forecast_updated,
                        "forecast_url": resolved["forecast_url"],
                        "grid_id": resolved["grid_id"],
                        "grid_x": resolved["grid_x"],
                        "grid_y": resolved["grid_y"],
                    },
                }
            )

        return documents

    def get_weather_documents(self, location: Any, limit: int = 50) -> list[dict]:
        limit = max(1, min(int(limit), 100))
        resolved = self.resolve_location(location)
        documents = self._fetch_alert_documents(resolved)
        documents.extend(self._fetch_forecast_documents(resolved))
        return documents[:limit]

    def get_weather_for_locations(
        self, locations: list[Any], limit: int = 50
    ) -> list[dict]:
        documents: list[dict] = []
        for location in locations:
            documents.extend(self.get_weather_documents(location, limit=limit))
        return documents
