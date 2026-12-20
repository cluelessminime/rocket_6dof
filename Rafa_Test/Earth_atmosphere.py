import ussa1976
import numpy as np
import matplotlib.pyplot as plt

def get_atmosphere_at_altitude(altitude_m):
    """
    Compute all 14 U.S. Standard Atmosphere 1976 variables at a single altitude.
    """
    z = np.array([altitude_m], dtype=float)
    ds = ussa1976.compute(z=z)
    
    result = {}
    for var in ds.data_vars:
        arr = ds[var].isel(z=0)  # Select the single altitude
        if arr.ndim == 0:
            # Scalar variable (only depended on 'z')
            result[var] = float(arr.item())
        else:
            # Multi-dimensional variable (e.g., indexed by 'species')
            dim = arr.dims[0]
            result[var] = {
                str(coord): float(arr.sel({dim: coord}).item())
                for coord in arr[dim].values
            }
            
    return result

# from Earth_atmosphere import get_atmosphere_at_altitude

# --- How to get Temperature, Pressure, and Density independently ---
#altitude_m = 10000  # 10 km

# Call once and grab the ones you need:
#atm = get_atmosphere_at_altitude(altitude_m)
#temperature = atm["t"]  # Air temperature [K]
#pressure = atm["p"]  # Air pressure [Pa]
#density = atm["rho"]  # Air density [kg/m^3]

# Or call directly for just a single variable:
#temperature = get_atmosphere_at_altitude(altitude_m)["t"]  # Temperature only [K]
#pressure = get_atmosphere_at_altitude(altitude_m)["p"]  # Pressure only [Pa]
#density = get_atmosphere_at_altitude(altitude_m)["rho"]  # Density only [kg/m^3]