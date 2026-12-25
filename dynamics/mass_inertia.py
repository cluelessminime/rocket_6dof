import numpy as np

# m_s - structural mass
# m_f - fuel mass
# m_o - oxidizer mass
# m_p = m_f + m_o - propellant mass 

def find_m_f(m_p, ox_fuel_ratio) -> float:

    m_f = m_p / (1 + ox_fuel_ratio)

    return m_f


def find_m_o(m_p, ox_fuel_ratio) -> float:

    m_o = m_p - m_p / (1 + ox_fuel_ratio)

    return m_o


def instant_mass(t, m_s, m_p_init, m_dot_p) -> float:

    mass = max(m_s + m_p_init - m_dot_p * t, m_s)

    return mass


def instant_mass_propellant(t, m_p_init, m_dot_p) -> float:

    return max(m_p_init - m_dot_p * t, 0)


def instant_cg(
        m_s,
        m_f,
        m_o,
        cg_s,
        cg_f,
        cg_o
) -> float:

    cg = (cg_s * m_s + cg_f * m_f + cg_o * m_o)/(m_s + m_f + m_o)

    return cg


def instant_cg_f(
        m_f,
        m_f_init,
        cg_f_init,
        cg_f_final
) -> float:

    cg_f = (1 - (m_f/m_f_init)) * cg_f_final + (m_f / m_f_init) * cg_f_init

    return cg_f


def instant_cg_o(
        m_o,
        m_o_init,
        cg_o_init,
        cg_o_final
) -> float:

    cg_o = (1 - (m_o/m_o_init)) * cg_o_final + (m_o / m_o_init) * cg_o_init

    return cg_o

# lengths (how much is left in the tanks)
def find_L_f(cg_f, cg_f_final) -> float:

    L_f = 2 * (cg_f - cg_f_final)

    return L_f

def find_L_o(cg_o, cg_o_final) -> float:

    L_o = 2 * (cg_o - cg_o_final)

    return L_o

# distances (how far away from vehicle CG)
def find_d_s(cg, cg_s) -> float:

    d_s = cg - cg_s

    return d_s

def find_d_f(cg, cg_f) -> float:

    d_f = cg - cg_f

    return d_f
    
def find_d_o(cg, cg_o) -> float:

    d_o = cg - cg_o
    
    return d_o

def inertia_tensor(
        m_s,
        m_f,
        m_o,
        D_j,
        L_s,
        L_f,
        L_o,
        d_s,
        d_f,
        d_o
) -> np.ndarray:

    J_zz = (1/8) * (m_s + m_f + m_o) * D_j**2

    J_s =  (1/12) * (m_s*L_s**2 + m_f*L_f**2 + m_o*L_o**2) + m_s*d_s**2 + m_f*d_f**2 + m_o*d_o**2

    return np.diag([J_s, J_s, J_zz])

def inertia_tensor_dot(
        m_s,
        m_f,
        m_o,
        m_f_init,
        m_o_init,
        m_dot_p,
        ox_fuel_ratio,
        D_j,
        cg_s,
        cg_f,
        cg_o,
        cg_f_init,
        cg_f_final,
        cg_o_init,
        cg_o_final
) -> np.ndarray:

    # Mass derivatives
    m_f_dot = -find_m_f(m_dot_p, ox_fuel_ratio) if m_f > 0 else 0.0
    m_o_dot = -find_m_o(m_dot_p, ox_fuel_ratio) if m_o > 0 else 0.0

    # Propellant CG derivatives
    cg_f_dot = (cg_f_init - cg_f_final) * m_f_dot / m_f_init
    cg_o_dot = (cg_o_init - cg_o_final) * m_o_dot / m_o_init

    # Total CG and its derivative
    cg = instant_cg(m_s, m_f, m_o, cg_s, cg_f, cg_o)

    cg_dot = (
        m_f_dot * (cg_f - cg)
        + m_o_dot * (cg_o - cg)
        + m_f * cg_f_dot
        + m_o * cg_o_dot
    ) / (m_s + m_f + m_o)

    # Propellant lengths and their derivatives
    L_f = find_L_f(cg_f, cg_f_final)
    L_o = find_L_o(cg_o, cg_o_final)

    L_f_dot = 2 * cg_f_dot
    L_o_dot = 2 * cg_o_dot

    # Distances and their derivatives
    d_s = find_d_s(cg, cg_s)
    d_f = find_d_f(cg, cg_f)
    d_o = find_d_o(cg, cg_o)

    d_s_dot = cg_dot
    d_f_dot = cg_dot - cg_f_dot
    d_o_dot = cg_dot - cg_o_dot

    # Longitudinal inertia derivative
    J_zz_dot = (1/8) * (m_f_dot + m_o_dot) * D_j**2

    # Transverse inertia derivative
    J_s_dot = (
        (1/12) * (
            m_f_dot * L_f**2 + 2 * m_f * L_f * L_f_dot
            + m_o_dot * L_o**2 + 2 * m_o * L_o * L_o_dot
        )
        + 2 * m_s * d_s * d_s_dot
        + m_f_dot * d_f**2 + 2 * m_f * d_f * d_f_dot
        + m_o_dot * d_o**2 + 2 * m_o * d_o * d_o_dot
    )

    return np.diag([J_s_dot, J_s_dot, J_zz_dot])