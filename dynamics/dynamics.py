import numpy as np
from dataclasses import dataclass

from aero_coefficients import *
from mass_inertia import *
from thrust import *
from Earth_atmosphere import *

# Plan: 6-DOF Rocket simulator,
# Goal: Rotating Earth, Wind, Atmosphere, Gravity, Analytical Aerodynamics and Table-based, Thrust, Mass properties, GNC orientated
# 1st Goals:
#   Model Earth Atmosphere function (altitude, temperature, pressure, density). 
#   Gravity model (altitude, latitude, longitude).
#   6-DOF Rotating Earth dynamics simulation + Mass Constant + Constant (CL, CD, Cm). 

def state_derivative(
        t: float,       #current time in seconds
        y: np.ndarray,  #current state
        config: dict    #config rocket.toml as dict
) -> np.ndarray:

    # Configuration parameters

    m_s = config["mass"]["m_s"]
    m_o_init = config["mass"]["m_init_o"]
    m_f_init = config["mass"]["m_init_f"]
    m_dot_p = config["mass"]["m_dot_p"]

    m_p_init = m_o_init + m_f_init
    ox_fuel_ratio = m_o_init / m_f_init

    cg_s = config["cg"]["cg_s"]
    cg_f_init = config["cg"]["cg_f_init"]
    cg_f_final = config["cg"]["cg_f_final"]
    cg_o_init = config["cg"]["cg_o_init"]
    cg_o_final = config["cg"]["cg_o_final"]

    T_SL = config["thrust"]["T_SL"]
    T_vac = config["thrust"]["T_vac"]

    S_ref = config["geometry"]["S_ref"]
    L_ref = config["geometry"]["L_ref"]
    D_ref = config["geometry"]["D_ref"]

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
    L = 0.5 * 1.225 * V**2 * S_ref * lift_coefficient(0,alpha,0,0) #[placeholders]
    D = 0.5 * 1.225 * V**2 * S_ref * drag_coefficient(0,alpha,0,0) #[placeholders]

    D_vec = - D * V_vec / V
    L_dir = np.cross(np.cross(V_vec, v_c, axis=0), V_vec, axis=0)
    L_vec = L * L_dir / np.linalg.norm(L_dir)

    L_prime_vec = R @ L_vec
    D_prime_vec = R @ D_vec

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
    m_total = instant_mass(t, m_s, m_p_init, m_dot_p)
    m_p = instant_mass_propellant(t, m_p_init, m_dot_p)
    m_f = find_m_f(m_p, ox_fuel_ratio)
    m_o = find_m_o(m_p, ox_fuel_ratio)

    # centers of gravity [placeholders]
    cg_f = instant_cg_f(m_f, m_f_init, cg_f_init, cg_f_final)
    cg_o = instant_cg_o(m_o, m_o_init, cg_o_init, cg_o_final)
    cg = instant_cg(m_s, m_f, m_o, cg_s, cg_f, cg_o)

    # inertia tensor [placeholders]
    L_f = find_L_f(cg_f, cg_f_final)
    L_o = find_L_o(cg_o, cg_o_final)
    d_s = find_d_s(cg, cg_s)
    d_f = find_d_f(cg, cg_f)
    d_o = find_d_o(cg, cg_o)

    J = inertia_tensor(m_s, m_f, m_o, D_ref, L_ref, L_f, L_o, d_s, d_f, d_o)

    # gravity
    g = 9.8

    # linear accelerations
    forces = np.array([
            [T_vec[0] + D_vec[0] + L_vec[0]],
            [T_vec[1] + D_vec[1] + L_vec[1]],
            [T_vec[2] + D_vec[2] + L_vec[2] + m_total * g]
        ])

    a = (1/m_total) * forces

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




