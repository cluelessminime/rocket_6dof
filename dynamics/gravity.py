import numpy as np
from earth_geometry import geographic_to_ecef


# Earth constants
MU = 3.986004418e14    # Gravitational parameter [m³/s²]
R_E = 6378137.0        # Equatorial radius [m]
J2 = 1.0826298213e-3   # Second zonal harmonic [-]


def get_gravity(r_e: np.ndarray, include_j2: bool = True) -> np.ndarray:

    r_e = np.asarray(r_e, dtype=float)

    original_shape = r_e.shape
    r_e = r_e.reshape(3)

    x, y, z = r_e

    r = np.linalg.norm(r_e)

    if r == 0:
        raise ValueError("Position cannot be at Earth's centre")

    # Central gravitational acceleration
    g_central = -MU / r**3 * r_e

    if not include_j2:
        return g_central.reshape(original_shape)

    # J2 correction
    factor = 1.5 * J2 * MU * R_E**2 / r**5
    k = 5 * z**2 / r**2

    g_j2 = factor * np.array([
        x * (k - 1),
        y * (k - 1),
        z * (k - 3)
    ])

    return (g_central + g_j2).reshape(original_shape)


def get_site_gravity(
        latitude: float,
        longitude: float,
        altitude: float = 0.0,
        include_j2: bool = True
) -> np.ndarray:

    r_e = geographic_to_ecef(latitude, longitude, altitude)

    return get_gravity(r_e, include_j2)