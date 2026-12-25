"""Simplified pressure interpolation between configured thrust endpoints."""

import numpy as np

def thrust(thrust_vac, thrust_sl, pressure_sl, pressure):
    return thrust_vac + (thrust_sl - thrust_vac) * (pressure / pressure_sl)

def jet_damping(m_dot_p, cg, z_nozzle, R_nozzle, omega):

    l = cg - z_nozzle

    K_jet = m_dot_p * np.diag([
        l**2 + R_nozzle**2 / 4,
        l**2 + R_nozzle**2 / 4,
        R_nozzle**2 / 2
    ])

    return -K_jet @ omega
