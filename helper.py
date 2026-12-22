# Plan: 6-DOF Rocket simulator,
# Goal: Rotating Earth, Wind, Atmosphere, Gravity, Analytical Aerodynamics and Table-based, Thrust, Mass properties, GNC orientated
# 1st Goals:
#   (ECI, ECEF, NED/ENU, Body)
#   Model Earth Atmosphere function (altitude, temperature, pressure, density). 
#   Gravity model (altitude, latitude, longitude).
#   6-DOF Rotating Earth dynamics simulation + Mass Constant + Constant (CL, CD, Cm) + Quaternions. 


# Plan: Andre change to quaternions, add rotating earth, and latitude and longitude gravity and height, atmosphere, model
# Validate with Rafa
# Rafa implements cg,cp bla bla bla Jet damping
# Andre wind

# Rafa Assumptions: Interpol inertia and varying mass and thrust dependent (done), Constant aerodynamics (to change), Varying cg (to change).