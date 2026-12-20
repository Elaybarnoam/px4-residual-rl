"""Coordinate conversion shared by training rewards and evaluation."""

import numpy as np


def position_ned(truth, origin):
    """Project small global displacements into an origin-centred WGS84 NED frame."""
    latitude = np.deg2rad(origin["latitude_deg"])
    eccentricity_squared = 6.69437999014e-3
    scale = 1 - eccentricity_squared * np.sin(latitude) ** 2
    radius = 6378137.0
    north_radius = radius * (1 - eccentricity_squared) / scale ** 1.5
    east_radius = radius / np.sqrt(scale)
    delta_lat = np.deg2rad(truth["latitude_deg"] - origin["latitude_deg"])
    delta_lon = np.deg2rad((truth["longitude_deg"] - origin["longitude_deg"] + 180) % 360 - 180)
    altitude = origin["altitude_m"]
    return np.array([
        delta_lat * (north_radius + altitude),
        delta_lon * (east_radius + altitude) * np.cos(latitude),
        altitude - truth["altitude_m"],
    ])
