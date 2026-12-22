import numpy as np
from pyproj import Transformer


GEOGRAPHIC_TO_ECEF = Transformer.from_crs(
    "EPSG:4979", "EPSG:4978", always_xy=True
)

ECEF_TO_GEOGRAPHIC = Transformer.from_crs(
    "EPSG:4978", "EPSG:4979", always_xy=True
)


def geographic_to_ecef(latitude, longitude, altitude) -> np.ndarray:

    x, y, z = GEOGRAPHIC_TO_ECEF.transform(
        longitude,
        latitude,
        altitude
    )

    return np.array([x, y, z])


def ecef_to_geographic(r_e: np.ndarray) -> np.ndarray:

    x, y, z = np.asarray(r_e).reshape(3)

    longitude, latitude, altitude = ECEF_TO_GEOGRAPHIC.transform(
        x, y, z
    )

    return np.array([latitude, longitude, altitude])


def get_altitude(r_e: np.ndarray) -> float:

    return float(ecef_to_geographic(r_e)[2])


def get_height_above_ground(r_e: np.ndarray, ground_altitude: float) -> float:

    return get_altitude(r_e) - ground_altitude