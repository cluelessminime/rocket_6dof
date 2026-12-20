import numpy as np

from aero_coefficients import *
from thrust import *
from Earth_atmosphere import *
from ODE_solver import *

# Plan: 6-DOF Rocket simulator,
# Goal: Rotating Earth, Wind, Atmosphere, Gravity, Analytical Aerodynamics and Table-based, Thrust, Mass properties, GNC orientated
# 1st Goals:
#   Model Earth Atmosphere function (altitude, temperature, pressure, density). 
#   Gravity model (altitude, latitude, longitude).
#   6-DOF Rotating Earth dynamics simulation + Mass Constant + Constant (CL, CD, Cm). 

def state_derivative(
        t: float,
        y: np.ndarray,
) -> np.ndarray:

    # State definitions
    # y = [ R_x, R_y, R_z, V_x, V_y, V_z, phi (pitch-x), theta (yaw-y), psi (roll-z), omega_x, omega_y, omega_z ]
    # ^^ all in earth frame, angles in rad

    dy = np.zeros_like(y)

    sel_R_x = 0
    sel_R_y = 1
    sel_R_z = 2

    sel_V_x = 3
    sel_V_y = 4
    sel_V_z = 5

    sel_phi     = 6
    sel_theta   = 7
    sel_psi     = 8

    sel_omega_x = 9
    sel_omega_y = 10
    sel_omega_z = 11


    # Earth-body frame rotation matrix

    # v' = Rv
    # v = R^T v'

    # v is the vector in earth frame
    # v' is the vector in body frame (v prime)

    c = np.cos
    s = np.sin

    R = np.array([
        [c(y[sel_psi])*c(y[sel_theta]),
        s(y[sel_psi])*c(y[sel_theta]),
        -s(y[sel_theta])],

        [c(y[sel_psi])*s(y[sel_phi])*s(y[sel_theta]) - c(y[sel_phi])*s(y[sel_psi]),
        c(y[sel_phi])*c(y[sel_psi]) + s(y[sel_phi])*s(y[sel_psi])*s(y[sel_theta]),
        c(y[sel_theta])*s(y[sel_phi])],

        [s(y[sel_phi])*s(y[sel_psi]) + c(y[sel_phi])*c(y[sel_psi])*s(y[sel_theta]),
        c(y[sel_phi])*s(y[sel_psi])*s(y[sel_theta]) - c(y[sel_psi])*s(y[sel_phi]),
        c(y[sel_phi])*c(y[sel_theta])]
    ])


    # Body frame, aligned with z
    v_prime_c = np.array([
        [0],
        [0],
        [1]
    ])

    v_c = R.T @ v_prime_c

    # Velocity vector in earth frame
    V_vec = np.array([
        [y[sel_V_x]],
        [y[sel_V_y]],
        [y[sel_V_z]]
    ])

    V = np.linalg.norm(V_vec)

    # angle of attack
    cos_alpha = (V_vec.T @ v_c).item() / (V * np.linalg.norm(v_c))
    alpha = np.arccos(np.clip(cos_alpha, -1.0, 1.0))

    # aero forces, directions and moments
    L = 0.5 * 1.225 * V**2 * 1 * lift_coefficient(0,alpha,0,0) #[placeholders]
    D = 0.5 * 1.225 * V**2 * 1 * drag_coefficient(0,alpha,0,0) #[placeholders]

    D_vec = - D * V_vec / V
    L_dir = np.cross(np.cross(V_vec, v_c, axis=0), V_vec, axis=0)
    L_vec = L * L_dir / np.linalg.norm(L_dir)

    L_prime_vec = R @ L_vec
    D_prime_vec = D @ D_vec

    aeroforces_prime = np.array([
        [L_prime_vec[1] + D_prime_vec[1]],
        [-L_prime_vec[0] - D_prime_vec[0]],
        [0]
    ])

    M_aero = cop_position(0,alpha,0,0) * aeroforces_prime



    # thrust [placeholders]

    T = thrust(0,0,0,0) #[placeholders]

    T_vec = T * v_c



    # moments [placeholders]

    M = M_aero



    # mass [placeholders]

    mass = 1



    # inertia tensor [placeholders]

    J = np.diag([1, 1, 1])



    # gravity

    g = 9.8



    # linear accelerations

    forces = np.array([
            [T_vec[0] + D_vec[0] + L_vec[0]],
            [T_vec[1] + D_vec[1] + L_vec[1]],
            [T_vec[2] + D_vec[2] + L_vec[2] + mass * g]
        ])

    a = (1/mass) * forces

    # angular accelerations
    
    J_inv = np.diag([1/J[0,0], 1/J[1,1], 1/J[2,2]])

    omega = np.array([
        [y[sel_omega_x]],
        [y[sel_omega_y]],
        [y[sel_omega_z]]
    ])

    omega_dot = J_inv @ (M - np.cross(omega, J @ omega, axis=0))

    # calculate deltas
    dy[sel_R_x] = y[sel_V_x]
    dy[sel_R_y] = y[sel_V_y]
    dy[sel_R_z] = y[sel_V_z]

    dy[sel_phi] = y[sel_omega_x]
    dy[sel_theta] = y[sel_omega_y]
    dy[sel_psi] = y[sel_omega_z]

    dy[sel_V_x] = a[0]
    dy[sel_V_y] = a[1]
    dy[sel_V_z] = a[2]

    dy[sel_omega_x] = omega_dot[0]
    dy[sel_omega_y] = omega_dot[1]
    dy[sel_omega_z] = omega_dot[2]

    return dy




