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
initial_height_m = 0.0
initial_velocity_enu = np.zeros(3)  # Initially stationary # [E, N, U], m/s
initial_body_rates = np.array([0.0, 0.0, 0.0])  # No initial rotation # rad/s, body wrt ECEF roll-yaw-pitch (x,y,z)


# Optional scalar-first Body -> ECEF quaternion [w, x, y, z].
# None initializes body +X = Up, +Y = East, +Z = North.
initial_quaternion_b_to_e = None

# Earth model
OMEGA_E = 7.292115e-5  # rad/s (set to zero for nonrotating-frame checks)
include_j2 = True

# Constant synthetic mass and inertia about the centre of mass.
mass_kg = 100
mass_wet_kg = 100
mass_dry_kg = 50
isp_s = 250
g0 = 9.800665

inertia_wet_kg_m2 = np.diag([1.1, 200.0, 200.0])
inertia_dry_kg_m2 = np.diag([0.6, 100.0, 100.0])

inertia_kg_m2 = np.diag([0.02, 0.03, 0.03])

# Reference aerodynamic area and length
reference_area_m2 = 0.01
reference_length_m = 5.0
# Distance from CG to nozzle exit plane [m] (positive value)
jet_damping_arm_m = 2.0  # e.g., l_e = x_cg - x_nozzle

# Constant aerodynamic coefficients for the verification case
CD = 0.3
CL = 0.0
Cm = 0.0

# Constant body-frame force applied through the centre of mass.
# Its direction is body +X. No thrust torque is added.
# Constant propulsion model
thrust_N = 5000.0
burn_time_s = 7

# Prescribed wind in NED [North, East, Down] [m/s] relative to the rotating Earth.
wind_ned = np.array([5.0, 2.0, 0.0])  # e.g., np.array([5.0, 2.0, 0.0])

# Convert geodetic latitude and longitude to radians
lat = np.deg2rad(site_latitude)
lon = np.deg2rad(site_longitude)

# Rotation matrix from NED to ECEF
# Columns are the unit vectors of N, E, D expressed in ECEF coordinates
R_ned_to_ecef = np.array([
    [-np.sin(lat) * np.cos(lon), -np.sin(lon), -np.cos(lat) * np.cos(lon)],
    [-np.sin(lat) * np.sin(lon),  np.cos(lon), -np.cos(lat) * np.sin(lon)],
    [ np.cos(lat),                0.0,         -np.sin(lat)              ]
])

# Transform wind vector from NED to ECEF
wind_ecef = R_ned_to_ecef @ wind_ned

# Fixed-step integration settings
dt_s = 0.05
duration_s = 500

# Output
show_plots = True
plot_filename = "test_simulation.png"


#Thrust vectoring, aerodynamic and mass thinking, 