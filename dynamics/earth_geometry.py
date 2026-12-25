import numpy as np
from pyproj import Transformer


GEOGRAPHIC_TO_ECEF = Transformer.from_crs(
    "EPSG:4979", "EPSG:4978", always_xy=True
)

ECEF_TO_GEOGRAPHIC = Transformer.from_crs(
    "EPSG:4978", "EPSG:4979", always_xy=True
)

WGS84_A = 6378137.0
WGS84_F = 1.0 / 298.257223563
WGS84_E2 = WGS84_F * (2.0 - WGS84_F)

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

def enu_to_ecef(latitude_deg, longitude_deg):
    lat, lon = np.deg2rad([latitude_deg, longitude_deg])
    s, c = np.sin(lat), np.cos(lat)
    sl, cl = np.sin(lon), np.cos(lon)
    return np.array([[-sl, -s*cl, c*cl],
                     [ cl, -s*sl, c*sl],
                     [0.0,     c,    s]])


def site_ecef(latitude_deg, longitude_deg, height_m):
    lat, lon = np.deg2rad([latitude_deg, longitude_deg])
    c, s = np.cos(lat), np.sin(lat)
    N = WGS84_A / np.sqrt(1.0 - WGS84_E2*s*s)
    return np.array([(N + height_m)*c*np.cos(lon),
                     (N + height_m)*c*np.sin(lon),
                     (N*(1.0-WGS84_E2) + height_m)*s])


def body_to_ecef(q):
    q = np.asarray(q, dtype=float)
    n = np.linalg.norm(q)
    if n == 0 or not np.isfinite(n):
        raise ValueError("Invalid quaternion in simulation history.")
    w, x, y, z = q/n
    return np.array([
        [1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y)],
        [2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x)],
        [2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)]])