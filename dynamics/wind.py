import numpy as np
from earth_geometry import enu_to_ecef


def get_wind(config):

    site = config["launch_site"]

    R = enu_to_ecef(
        site["latitude"],
        site["longitude"]
    )

    wind_enu = np.array(
        config["wind"]["velocity_enu"]
    ).reshape(3, 1)

    return R @ wind_enu