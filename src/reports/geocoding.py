"""Browser geolocation parsing and reverse geocoding helpers for Phase 3.

These helpers keep user-detected coordinates and approximate street addresses
completely separate from Gemini's visual analysis.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import requests

NOMINATIM_REVERSE_URL = "https://nominatim.openstreetmap.org/reverse"
NOMINATIM_USER_AGENT = "CivicSight-AI/1.0 (educational civic issue reporting app)"

GEOLOCATION_JS = """
new Promise((resolve) => {
    if (!navigator.geolocation) {
        resolve({ ok: false, code: 0, message: "Geolocation is not supported by this browser." });
        return;
    }
    navigator.geolocation.getCurrentPosition(
        (pos) => {
            resolve({
                ok: true,
                latitude: pos.coords.latitude,
                longitude: pos.coords.longitude,
                accuracy: pos.coords.accuracy
            });
        },
        (err) => {
            resolve({
                ok: false,
                code: err.code || -1,
                message: err.message || "Unable to retrieve location."
            });
        },
        { enableHighAccuracy: true, timeout: 10000, maximumAge: 0 }
    );
})
"""

GEOLOCATION_ERROR_MESSAGES = {
    0: "Your browser does not support location detection. Please click the map or enter coordinates manually.",
    1: "Location permission was denied. Please allow location access in your browser settings, or select the location manually on the map.",
    2: "Your current location is temporarily unavailable. Please check GPS/network services or pin the issue manually on the map.",
    3: "Location detection timed out. Please try again or click the map to set the location manually.",
}


def parse_geolocation_result(raw_result: Any) -> Tuple[Optional[Dict[str, float]], Optional[str]]:
    """Parse a response from the browser Geolocation API promise.

    Returns:
        (coords_dict, error_message) where:
        - coords_dict has keys 'latitude', 'longitude', and optional 'accuracy' on success.
        - error_message is a user-friendly string on failure.
        - (None, None) when the browser has not responded yet.
    """
    if raw_result is None:
        return None, None

    if not isinstance(raw_result, dict):
        return None, "Received an unexpected response from the browser location service."

    if raw_result.get("ok") is True:
        try:
            lat = float(raw_result["latitude"])
            lon = float(raw_result["longitude"])
        except (KeyError, TypeError, ValueError):
            return None, "Detected location coordinates were invalid. Please try again."

        if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
            return None, "Detected coordinates are out of valid range. Please select the location manually."

        coords: Dict[str, float] = {
            "latitude": round(lat, 6),
            "longitude": round(lon, 6),
        }
        accuracy = raw_result.get("accuracy")
        if isinstance(accuracy, (int, float)):
            coords["accuracy"] = round(float(accuracy), 1)
        return coords, None

    code = raw_result.get("code", -1)
    if code in GEOLOCATION_ERROR_MESSAGES:
        return None, GEOLOCATION_ERROR_MESSAGES[code]

    return None, (
        "Could not detect your current location. Please try again or select the "
        "issue location manually on the map."
    )


def reverse_geocode(
    latitude: float,
    longitude: float,
    *,
    timeout: float = 6.0,
    http_get: Any = requests.get,
) -> Optional[str]:
    """Look up an approximate street address using OpenStreetMap Nominatim.

    Returns None gracefully if the service is unreachable, rate-limited, or
    returns no address.
    """
    try:
        response = http_get(
            NOMINATIM_REVERSE_URL,
            params={
                "format": "jsonv2",
                "lat": f"{latitude:.6f}",
                "lon": f"{longitude:.6f}",
                "zoom": 18,
                "addressdetails": 1,
            },
            headers={"User-Agent": NOMINATIM_USER_AGENT},
            timeout=timeout,
        )
        if response.status_code != 200:
            return None
        data = response.json()
        display_name = data.get("display_name")
        if isinstance(display_name, str) and display_name.strip():
            return display_name.strip()
        return None
    except Exception:
        return None
