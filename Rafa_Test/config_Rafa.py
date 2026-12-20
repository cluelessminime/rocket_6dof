"""Configuration for a short synthetic 6-DOF verification case.

All quantities use SI units unless the name ends in _deg.
The values below are illustrative and are not a physical vehicle definition.
"""

import numpy as np

# WGS84 reference site (geographic coordinates)
site_latitude = 38.448
site_longitude = -122.4194

# Initial conditions (relative to a local East-North-Up frame).
# Height is above the WGS84 ellipsoid, not above the terrain.
site_ground_height_m = 0.0   # Assumed ground height above WGS84
initial_height_m = site_ground_height_m
initial_velocity_enu = np.zeros(3)  # Initially stationary # [E, N, U], m/s
initial_body_rates = np.zeros(3)    # No initial rotation # rad/s, body wrt ECEF


# Optional scalar-first Body -> ECEF quaternion [w, x, y, z].
# None initializes body +X = Up, +Y = East, +Z = North.
initial_quaternion_b_to_e = None

# Earth model
OMEGA_E = 7.292115e-5  # rad/s (set to zero for nonrotating-frame checks)
include_j2 = True

# Constant synthetic mass and inertia about the centre of mass.
mass_kg = 100
inertia_kg_m2 = np.diag([0.02, 0.03, 0.03])

# Reference aerodynamic area and length
reference_area_m2 = 0.01
reference_length_m = 0.1

# Constant aerodynamic coefficients for the verification case
CD = 0.30
CL = 0.0
Cm = 0.0

# Constant body-frame force applied through the centre of mass.
# Its direction is body +X. No thrust torque is added.
# Constant propulsion model
thrust_N = 5000.0
burn_time_s = 5.0

# Prescribed wind in ECEF, relative to the rotating Earth [m/s].
# A zero vector is used for the initial verification case.
wind_ecef = np.zeros(3)

# Fixed-step integration settings
dt_s = 0.05
duration_s = 500

# Output
show_plots = True
plot_filename = "test_simulation.png"
