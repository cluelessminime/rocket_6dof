"""Simplified pressure interpolation between configured thrust endpoints."""


def thrust(thrust_vac, thrust_sl, pressure_sl, pressure):
    return thrust_vac + (thrust_sl - thrust_vac) * (pressure / pressure_sl)
