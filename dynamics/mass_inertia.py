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

def instant_mass(
        t,
        m_s,
        m_p_init,
        m_dot_p
) -> float:

    mass = max(m_s + m_p_init - m_dot_p * t, m_s)

    return mass

def instant_mass_propellant(t, m_p_init, m_dot_p) -> float:

    return max(m_p_init - m_dot_p * t, 0)

def instant_cg(
        m_s,
        ox_fuel_ratio,
        m_p,
        cg_s,
        cg_f,
        cg_o
) -> float:

    m_f = find_m_f(m_p, ox_fuel_ratio)
    m_o = find_m_o(m_p, ox_fuel_ratio)

    cg = (cg_s * m_s + cg_f * m_f + cg_o * m_o)/(m_s + m_p)

    return cg

def instant_cg_f(
        m_f,
        m_init_f,
        cg_init_f,
        cg_fin_f
) -> float:

    cg_f = (1 - (m_f/m_init_f)) * cg_fin_f + (m_f / m_init_f) * cg_init_f

    return cg_f

def instant_cg_o(
        m_o,
        m_init_o,
        cg_init_o,
        cg_fin_o
) -> float:

    cg_o = (1 - (m_o/m_init_o)) * cg_fin_o + (m_o / m_init_o) * cg_init_o

    return cg_o

def inertia_tensor(
        m_s,
        ox_fuel_ratio,
        m_p,
        D_j,
        L_s,
        L_f,
        L_o,
        d_s,
        d_f,
        d_o
) -> np.ndarray:

    m_f = find_m_f(m_p, ox_fuel_ratio)
    m_o = find_m_o(m_p, ox_fuel_ratio)

    J_zz = (1/8) * (m_s + m_p) * D_j**2

    J_s =  (1/12) * (m_s*L_s**2 + m_f*L_f**2 + m_o*L_o**2) + m_s*d_s**2 + m_f*d_f**2 + m_o*d_o**2

    return np.diag([J_s, J_s, J_zz])

# lengths
def find_L_f(cg_f, cg_fin_f) -> float:

    L_f = 2 * (cg_f - cg_fin_f)

    return L_f

def find_L_o(cg_o, cg_fin_o) -> float:

    L_o = 2 * (cg_o - cg_fin_o)

    return L_o

# distances
def find_d_s(cg, cg_s) -> float:

    d_s = cg - cg_s

    return d_s

def find_d_f(cg, cg_f) -> float:

    d_f = cg - cg_f

    return d_f
    
def find_d_o(cg, cg_o) -> float:

    d_o = cg - cg_o
    
    return d_o