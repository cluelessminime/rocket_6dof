import numpy as np

def rk4_step(
        dynamics: callable,
        t: float,
        y: np.ndarray,
        dt: float,
        config: dict
) -> np.ndarray:

    k1 = dynamics(t, y, config)

    k2 = dynamics(t + dt/2, y + dt/2 * k1, config)

    k3 = dynamics(t + dt/2, y + dt/2 * k2, config)

    k4 = dynamics(t + dt, y + dt * k3, config)

    y_next = y + dt/6 * (k1 + 2*k2 + 2*k3 + k4)

    return y_next

def euler_step(
        dynamics: callable,
        t: float,
        y: np.ndarray,
        dt: float,
        config: dict
) -> np.ndarray:

    dy = dynamics(t, y, config)

    y_next = y + dt * dy

    return y_next