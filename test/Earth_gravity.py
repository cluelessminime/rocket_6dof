
import numpy as np
from pyproj import Transformer
from config_Rafa import site_latitude, site_longitude


# WGS84 Earth constants (SI units)
MU = 3.986004418e14       # Gravitational parameter [m^3/s^2]
R_E = 6378137.0          # Equatorial reference radius [m]
J2 = 1.0826298213e-3     # Second zonal harmonic [-]


# WGS84 geographic coordinates to ECEF Cartesian coordinates
transformer = Transformer.from_crs(
    "EPSG:4979",
    "EPSG:4978",
    always_xy=True
)


def get_site_position(altitude_m=0.0):
    """
    Calculate the ECEF position of the launch site using
    the latitude and longitude defined in config.py.

    Parameters
    ----------
    altitude_m : float
        Height above the WGS84 reference ellipsoid [m].

    Returns
    -------
    numpy.ndarray
        Launch site ECEF position vector [x, y, z] [m].
    """

    x, y, z = transformer.transform(
        site_longitude,
        site_latitude,
        altitude_m
    )

    return np.array([x, y, z])


def get_gravity(r_e, include_j2=True):
    """
    Calculate Earth's gravitational acceleration in ECEF
    coordinates, including the J2 perturbation.

    Parameters
    ----------
    r_e : numpy.ndarray
        ECEF position vector [x, y, z] [m].

    include_j2 : bool
        True: central gravity + J2 correction.
        False: spherical gravity only.

    Returns
    -------
    numpy.ndarray
        ECEF gravitational acceleration vector [m/s^2].

    Notes
    -----
    Does not include centrifugal or Coriolis acceleration.
    Intended for positions outside the Earth.
    """

    r_e = np.asarray(r_e, dtype=float)

    x, y, z = r_e

    # Distance from the centre of the Earth
    r = np.linalg.norm(r_e)

    if r == 0:
        raise ValueError("Position cannot be at Earth's centre.")

    # Central gravitational acceleration
    g_central = -MU / r**3 * r_e

    if not include_j2:
        return g_central

    # J2 perturbation
    factor = 1.5 * J2 * MU * R_E**2 / r**5
    q = 5 * z**2 / r**2

    g_j2 = factor * np.array([
        x * (q - 1),
        y * (q - 1),
        z * (q - 3)
    ])

    return g_central + g_j2


def get_site_gravity(altitude_m=0.0, include_j2=True):
    """
    Calculate gravitational acceleration at the launch site.

    Returns
    -------
    numpy.ndarray
        Launch site gravitational acceleration in ECEF [m/s^2].
    """

    r_e = get_site_position(altitude_m)

    return get_gravity(r_e, include_j2)


# --- Example: Calling these functions from another file ---

# from Earth_gravity import get_gravity, get_site_gravity
# from Earth_gravity import get_site_position
# import numpy as np

# Calculate launch site ECEF position
# r_site = get_site_position()

# Calculate local Earth radius at the reference surface
# radius_site = np.linalg.norm(r_site)

# Calculate gravitational acceleration at the launch site
# g_site = get_site_gravity()

# Calculate gravity at any given ECEF position
# g_e = get_gravity(r_e)

# Calculate gravitational acceleration magnitude
# g_magnitude = np.linalg.norm(g_site)
