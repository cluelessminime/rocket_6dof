import numpy as np

def thrust(
        thrust_vac,
        thrust_sl,
        rho_sl,
        rho
) -> float:

    # TVC not assumed, thrust aligned with body axis
    
    thrust = thrust_vac * (thrust_sl - thrust_vac) * (rho/rho_sl)

    return 1