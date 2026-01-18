from __future__ import annotations

import math


class GeoProjector:
    def __init__(self, origin_lat: float, origin_lon: float) -> None:
        self.origin_lat = origin_lat
        self.origin_lon = origin_lon
        self._cos_lat = math.cos(math.radians(origin_lat))

    def local_to_geo(self, east_m: float, north_m: float) -> tuple[float, float]:
        lat = self.origin_lat + (north_m / 111_132.0)
        lon = self.origin_lon + (east_m / (111_132.0 * self._cos_lat))
        return lat, lon
