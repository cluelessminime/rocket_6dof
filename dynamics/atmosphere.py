import ussa1976
import numpy as np


# Generate atmospheric lookup table once
ALTITUDES = np.arange(0.0, 1000001.0, 100.0)

ATMOSPHERE = ussa1976.compute(
    z=ALTITUDES,
    variables=["t", "p", "rho"]
)

TEMPERATURE = ATMOSPHERE["t"].values
PRESSURE = ATMOSPHERE["p"].values
DENSITY = ATMOSPHERE["rho"].values


def get_atmosphere(altitude: float) -> tuple[float, float, float]:

    if not 0 <= altitude <= 1000000:
        raise ValueError("Altitude outside atmospheric model range")

    T = np.interp(altitude, ALTITUDES, TEMPERATURE)
    P = np.interp(altitude, ALTITUDES, PRESSURE)
    rho = np.interp(altitude, ALTITUDES, DENSITY)

    return T, P, rho