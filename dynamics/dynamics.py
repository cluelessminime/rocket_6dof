import numpy as np
from dataclasses import dataclass

from aero_coefficients import *
from mass_inertia import *
from thrust import *
from earth_geometry import *

from gravity import *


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

    # ECEF position and velocity, body-to-ECEF quaternion, body rates
    # relative to ECEF expressed in body coordinates.
    env = config["environment"]
    if env["enable_wind"] or config["aerodynamics"]["enable_fluctuations"]:
        raise NotImplementedError("Wind and coefficient fluctuations are not implemented.")

    dy = np.zeros_like(y)

    sel_R_x = 0
    sel_R_y = 1
    sel_R_z = 2

    sel_V_x = 3
    sel_V_y = 4
    sel_V_z = 5

    sel_q0      = 6
    sel_q1      = 7
    sel_q2      = 8
    sel_q3      = 9

    sel_omega_x = 10
    sel_omega_y = 11
    sel_omega_z = 12

    # Position vector in ECEF
    R_vec = np.array([
        [y[sel_R_x]],
        [y[sel_R_y]],
        [y[sel_R_z]]
    ])

    # Configuration parameters
    m_s = config["mass"]["m_s"]
    m_o_init = config["mass"]["m_o_init"]
    m_f_init = config["mass"]["m_f_init"]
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

    # Earth angular velocity, expressed in ECEF
    omega_e = np.array([
        [0.0],
        [0.0],
        [7.292115e-5]
    ])  # rad/s

    if not env["enable_earth_rotation"]:
        omega_e.fill(0.0)

    P_atm, rho = 101325.0, 1.225
    if env["enable_variable_atmosphere"]:
        from atmosphere import get_atmosphere
        _, P_atm, rho = get_atmosphere(get_altitude(R_vec))

    # Earth-body frame rotation matrix

    # v' = Rv
    # v = R^T v'

    # v is the vector in earth frame
    # v' is the vector in body frame (v prime)

    # Normalize a private copy for rotation at intermediate RK4 stages.
    y = y.copy()
    y[6:10] = normalize_quaternion(y[6:10])

    R = np.array([
        [1 - 2*(y[sel_q2]**2 + y[sel_q3]**2),
        2*(y[sel_q1]*y[sel_q2] + y[sel_q0]*y[sel_q3]),
        2*(y[sel_q1]*y[sel_q3] - y[sel_q0]*y[sel_q2])],

        [2*(y[sel_q1]*y[sel_q2] - y[sel_q0]*y[sel_q3]),
        1 - 2*(y[sel_q1]**2 + y[sel_q3]**2),
        2*(y[sel_q2]*y[sel_q3] + y[sel_q0]*y[sel_q1])],

        [2*(y[sel_q1]*y[sel_q3] + y[sel_q0]*y[sel_q2]),
        2*(y[sel_q2]*y[sel_q3] - y[sel_q0]*y[sel_q1]),
        1 - 2*(y[sel_q1]**2 + y[sel_q2]**2)]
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

    # Constant-coefficient demonstration model. No force at rest.
    D_vec = np.zeros_like(V_vec)
    L_vec = np.zeros_like(V_vec)
    alpha = 0.0
    if V > 1e-9:
        direction = V_vec / V
        cosine = (direction.T @ v_c).item()
        normal = v_c - cosine * direction
        sine = np.linalg.norm(normal)
        alpha = np.arctan2(sine, cosine)
        dynamic_force = 0.5 * rho * V**2 * S_ref
        D_vec = -dynamic_force * drag_coefficient(0, alpha, 0, 0, 0, 0) * direction
        if sine > 1e-10:
            L_vec = dynamic_force * lift_coefficient(0, alpha, 0, 0) * normal / sine

    # Preserve the original sign convention: pressure centre aft of CG.
    force_b = R @ (L_vec + D_vec)
    arm = cop_position(0, alpha, 0, 0)
    M = arm * np.array([[force_b[1, 0]], [-force_b[0, 0]], [0.0]])

    # mass [placeholders]
    m_total = instant_mass(t, m_s, m_p_init, m_dot_p)
    m_p = instant_mass_propellant(t, m_p_init, m_dot_p)
    m_f = find_m_f(m_p, ox_fuel_ratio)
    m_o = find_m_o(m_p, ox_fuel_ratio)

    T = thrust(T_vac, T_SL, 101325.0, P_atm) if m_p > 0 else 0.0
    T_vec = T * v_c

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

    if env["enable_variable_gravity"]:
        g_vec = get_gravity(R_vec, include_j2=True)
    else:
        g_vec = -9.80665 * R_vec / np.linalg.norm(R_vec)

    # Linear acceleration due to physical forces
    a_forces = (T_vec + D_vec + L_vec) / m_total

    # Coriolis acceleration
    a_coriolis = -2 * np.cross(omega_e, V_vec, axis=0)

    # Centrifugal acceleration
    a_centrifugal = -np.cross(
        omega_e,
        np.cross(omega_e, R_vec, axis=0),
        axis=0
    )

    # Linear acceleration in ECEF
    a = a_forces + g_vec + a_coriolis + a_centrifugal

    # Angular velocity relative to ECEF, expressed in Body
    omega = np.array([
        [y[sel_omega_x]],
        [y[sel_omega_y]],
        [y[sel_omega_z]]
    ])

    # Earth's angular velocity expressed in Body
    omega_earth_b = R @ omega_e

    # Inertial angular velocity expressed in Body
    omega_inertial = omega + omega_earth_b

    # Inertial rotational dynamics
    omega_dot_inertial = np.linalg.solve(
        J,
        M.reshape(3, 1) - np.cross(
            omega_inertial,
            J @ omega_inertial,
            axis=0
        )
    )

    # Angular acceleration relative to ECEF
    omega_dot = omega_dot_inertial + np.cross(
        omega,
        omega_earth_b,
        axis=0
    )

    # calculate deltas
    dy[sel_R_x] = y[sel_V_x]
    dy[sel_R_y] = y[sel_V_y]
    dy[sel_R_z] = y[sel_V_z]

    # quaternion propagation, hamilton product
    dy[sel_q0] = 0.5 * (
        -y[sel_q1]*y[sel_omega_x]
        -y[sel_q2]*y[sel_omega_y]
        -y[sel_q3]*y[sel_omega_z]
    )

    dy[sel_q1] = 0.5 * (
        y[sel_q0]*y[sel_omega_x]
        -y[sel_q3]*y[sel_omega_y]
        +y[sel_q2]*y[sel_omega_z]
    )

    dy[sel_q2] = 0.5 * (
        y[sel_q3]*y[sel_omega_x]
        +y[sel_q0]*y[sel_omega_y]
        -y[sel_q1]*y[sel_omega_z]
    )

    dy[sel_q3] = 0.5 * (
        -y[sel_q2]*y[sel_omega_x]
        +y[sel_q1]*y[sel_omega_y]
        +y[sel_q0]*y[sel_omega_z]
    )

    dy[3:6] = a.ravel()
    dy[10:13] = omega_dot.ravel()

    return dy

def euler_to_quaternion(phi, theta, psi) -> np.ndarray:

    c = np.cos
    s = np.sin

    q0 = c(phi/2)*c(theta/2)*c(psi/2) + s(phi/2)*s(theta/2)*s(psi/2)
    q1 = s(phi/2)*c(theta/2)*c(psi/2) - c(phi/2)*s(theta/2)*s(psi/2)
    q2 = c(phi/2)*s(theta/2)*c(psi/2) + s(phi/2)*c(theta/2)*s(psi/2)
    q3 = c(phi/2)*c(theta/2)*s(psi/2) - s(phi/2)*s(theta/2)*c(psi/2)

    return np.array([q0, q1, q2, q3])

def quaternion_to_euler(q: np.ndarray) -> np.ndarray:

    q0, q1, q2, q3 = normalize_quaternion(q)

    phi = np.arctan2(
        2*(q0*q1 + q2*q3),
        1 - 2*(q1**2 + q2**2)
    )

    theta = np.arcsin(
        np.clip(2*(q0*q2 - q3*q1), -1.0, 1.0)
    )

    psi = np.arctan2(
        2*(q0*q3 + q1*q2),
        1 - 2*(q2**2 + q3**2)
    )

    return np.array([phi, theta, psi])


def normalize_quaternion(q: np.ndarray) -> np.ndarray:

    norm = np.linalg.norm(q)

    if norm == 0:
        raise ValueError("Cannot normalize a zero quaternion")

    return q / norm
