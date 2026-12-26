
import numpy as np


def rk4_step(dynamics, t, state, dt):
    """
    Parameters
    ----------
    dynamics : callable
        Function returning the time derivative of the state:
        dynamics(t, state) -> dstate/dt.

    t : float
        Current simulation time [s].

    state : numpy.ndarray
        Current state vector.

    dt : float
        Integration time step [s].

    Returns
    -------
    numpy.ndarray
        Updated state vector at time t + dt.
    """

    k1 = dynamics(t, state)

    k2 = dynamics(t + dt / 2,
                  state + dt / 2 * k1)

    k3 = dynamics(t + dt / 2,
                  state + dt / 2 * k2)

    k4 = dynamics(t + dt,
                  state + dt * k3)

    next_state = state + dt / 6 * (
        k1 + 2 * k2 + 2 * k3 + k4
    )

    return next_state


# --- Example: Using RK4 in a 6-DOF simulation ---

# from RK4 import rk4_step
# from Dynamics import dynamics_6dof

# t = 0.0                       # Initial simulation time [s]
# dt = 0.01                     # Integration time step [s]
# state = initial_state.copy()  # Initial 6-DOF state vector

# The dynamics_6dof(t, state) function calculates and returns
# the time derivatives of the current state vector.

# Integrate the state from time t to t + dt
# state = rk4_step(dynamics_6dof, t, state, dt)

# Advance the simulation time
# t += dt