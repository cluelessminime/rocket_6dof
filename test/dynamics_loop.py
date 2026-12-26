"""Short, open-loop 6-DOF rigid-body verification simulation.

State convention (14 elements):
    y[0:3]   = position in ECEF [m]
    y[3:6]   = velocity relative to ECEF, expressed in ECEF [m/s]
    y[6:10]  = scalar-first unit quaternion, Body -> ECEF
    y[10:13] = angular velocity relative to ECEF, in Body [rad/s]
    y[13]    = current vehicle mass [kg]

Existing project modules:
    RK4.py              rk4_step(dynamics, t, state, dt)
    Earth_gravity.py    get_gravity(r_e, include_j2), get_site_position(height)
    Earth_atmosphere.py get_atmosphere_at_altitude(height)["rho"]

Run: python dynamics_mass.py (or replace your local dynamics.py)
"""

import numpy as np
import matplotlib.pyplot as plt
from pyproj import Transformer

import config_Rafa as cfg
from RK4 import rk4_step
from Earth_gravity import get_gravity, get_site_position
from Earth_atmosphere import get_atmosphere_at_altitude
from visualization import visualize_trajectory


# Keep the coordinate transformation outside the integration loop.
ECEF_TO_GEOGRAPHIC = Transformer.from_crs(
    "EPSG:4978", "EPSG:4979", always_xy=True
)


def normalized_quaternion(q):
    """Return a unit quaternion, guarding against an invalid zero norm."""
    n = np.linalg.norm(q)
    if not np.isfinite(n) or n == 0:
        raise ValueError("Invalid quaternion norm.")
    return np.asarray(q, dtype=float) / n


def quaternion_product(q1, q2):
    """Hamilton product of two scalar-first quaternions."""
    w1, v1 = q1[0], q1[1:]
    w2, v2 = q2[0], q2[1:]
    return np.concatenate((
        [w1 * w2 - np.dot(v1, v2)],
        w1 * v2 + w2 * v1 + np.cross(v1, v2)
    ))


def body_to_ecef_matrix(q):
    """Convert a scalar-first Body -> ECEF quaternion to a DCM."""
    w, x, y, z = normalized_quaternion(q)
    return np.array([
        [1 - 2*(y*y + z*z), 2*(x*y - w*z), 2*(x*z + w*y)],
        [2*(x*y + w*z), 1 - 2*(x*x + z*z), 2*(y*z - w*x)],
        [2*(x*z - w*y), 2*(y*z + w*x), 1 - 2*(x*x + y*y)]
    ])



def quaternion_to_euler(q):
    """Convert a scalar-first Body -> ECEF quaternion to 3-2-1 Euler angles [rad]."""
    w, x, y, z = normalized_quaternion(q)

    # Roll (phi)
    phi = np.arctan2(
        2 * (w*x + y*z),
        1 - 2 * (x*x + y*y)
    )

    # Pitch (theta)
    theta = np.arcsin(
        np.clip(2 * (w*y - z*x), -1.0, 1.0)
    )

    # Yaw (psi)
    psi = np.arctan2(
        2 * (w*z + x*y),
        1 - 2 * (y*y + z*z)
    )

    return np.array([phi, theta, psi])


def enu_to_ecef_matrix(latitude_deg, longitude_deg):
    """Columns are the local East, North and Up basis vectors in ECEF."""
    lat, lon = np.deg2rad([latitude_deg, longitude_deg])
    slat, clat = np.sin(lat), np.cos(lat)
    slon, clon = np.sin(lon), np.cos(lon)
    return np.array([
        [-slon, -slat*clon, clat*clon],
        [ clon, -slat*slon, clat*slon],
        [ 0.0,   clat,      slat]
    ])


def get_inertia(m, m_dot):
    """Linearly interpolate inertia tensor and compute I_dot from mass."""
    m_prop_total = cfg.mass_wet_kg - cfg.mass_dry_kg
    if m_prop_total <= 0.0:
        return cfg.inertia_dry_kg_m2, np.zeros((3, 3))
    
    frac = np.clip((m - cfg.mass_dry_kg) / m_prop_total, 0.0, 1.0)
    dI_dm = (cfg.inertia_wet_kg_m2 - cfg.inertia_dry_kg_m2) / m_prop_total
    
    I = cfg.inertia_dry_kg_m2 + frac * (cfg.inertia_wet_kg_m2 - cfg.inertia_dry_kg_m2)
    I_dot = dI_dm * m_dot if m_dot != 0.0 and 0.0 < frac <= 1.0 else np.zeros((3, 3))
    return I, I_dot

def get_altitude(r_e):
    """Return WGS84 ellipsoidal height [m], not height above ground."""
    _, _, altitude = ECEF_TO_GEOGRAPHIC.transform(*r_e)
    return float(altitude)

def get_height_above_ground(r_e):
    """
    Return height relative to the assumed ground level [m].
    """

    return get_altitude(r_e) - cfg.site_ground_height_m


def initial_state():
    """Build the 14-element state from the configuration file."""
    r_e = get_site_position(altitude_m=cfg.initial_height_m)
    R_enu_e = enu_to_ecef_matrix(cfg.site_latitude, cfg.site_longitude)
    v_e = R_enu_e @ cfg.initial_velocity_enu

    if cfg.initial_quaternion_b_to_e is None:
        # Default right-handed body axes: +X Up, +Y East, +Z North.
        # The corresponding rotation is Rz(longitude) Ry(-latitude).
        lat, lon = np.deg2rad([cfg.site_latitude, cfg.site_longitude])
        q_z = np.array([np.cos(lon/2), 0.0, 0.0, np.sin(lon/2)])
        q_y = np.array([np.cos(lat/2), 0.0, -np.sin(lat/2), 0.0])
        q_b_e = quaternion_product(q_z, q_y)
    else:
        q_b_e = np.asarray(cfg.initial_quaternion_b_to_e, dtype=float)

    return np.concatenate((
        r_e, v_e, normalized_quaternion(q_b_e), cfg.initial_body_rates, [cfg.mass_wet_kg]
    ))


def aerodynamic_loads(v_air_b, density):
    """Simplified constant-coefficient external loads in Body axes.

    Drag is opposite air-relative velocity. The illustrative lift direction
    is the projection of body -Z onto the plane normal to that velocity.
    Cm defines a moment about body +Y; all other aero moments are zero.
    The inputs are synthetic verification parameters, not measured aero data.
    """
    speed = np.linalg.norm(v_air_b)
    if speed < 1e-10:
        return np.zeros(3), np.zeros(3)

    v_hat = v_air_b / speed
    q_dyn = 0.5 * density * speed**2
    drag_b = -q_dyn * cfg.reference_area_m2 * cfg.CD * v_hat

    lift_ref = np.array([0.0, 0.0, -1.0])
    lift_dir = lift_ref - np.dot(lift_ref, v_hat) * v_hat
    norm = np.linalg.norm(lift_dir)
    lift_b = np.zeros(3)
    if norm > 1e-10:
        lift_b = q_dyn * cfg.reference_area_m2 * cfg.CL * lift_dir / norm

    moment_b = q_dyn * cfg.reference_area_m2 * cfg.reference_length_m * np.array(
        [0.0, cfg.Cm, 0.0]
    )
    return drag_b + lift_b, moment_b


def dynamics(t, state):
    """Evaluate the complete state derivative at time t for RK4.

    The force models are evaluated at the current stage state, not just
    at the start of the outer integration step.
    """
    r_e = state[0:3]
    v_e = state[3:6]
    q_b_e = state[6:10]
    omega_b_e_b = state[10:13]
    m = max(state[13], cfg.mass_dry_kg)  # Guard against dipping below dry mass

    R_b_e = body_to_ecef_matrix(q_b_e)
    R_e_b = R_b_e.T
    omega_e_e = np.array([0.0, 0.0, cfg.OMEGA_E])

    # Environment at this stage of the integration.
    altitude = get_altitude(r_e)

    # Prevent negative altitude inputs during RK4 trial stages.
    density = get_atmosphere_at_altitude(
        max(0.0, altitude)
        )["rho"]
    gravity_e = get_gravity(r_e, include_j2=cfg.include_j2)

    # Body-frame external loads. Wind is Earth-relative.
    v_air_b = R_e_b @ (v_e - cfg.wind_ecef)
    f_aero_b, moment_b = aerodynamic_loads(v_air_b, density)

    # Time-dependent propulsion & mass flow rate
    if t < cfg.burn_time_s and m > cfg.mass_dry_kg:
        thrust = cfg.thrust_N
        m_dot = -thrust / (cfg.isp_s * cfg.g0)
    else:
        thrust = 0.0
        m_dot = 0.0

    f_thrust_b = np.array([thrust, 0.0, 0.0])
    # Variable inertia
    I, I_dot = get_inertia(m, m_dot)
    
    # Translational kinematics and rotating-frame dynamics.
    r_dot = v_e
    v_dot = (
        R_b_e @ (f_aero_b + f_thrust_b) / m
        + gravity_e
        - 2.0 * np.cross(omega_e_e, v_e)
        - np.cross(omega_e_e, np.cross(omega_e_e, r_e))
    )

    # Quaternion kinematics: body-relative-to-ECEF angular rates.
    q_dot = 0.5 * quaternion_product(
        q_b_e, np.concatenate(([0.0], omega_b_e_b))
    )

    # Euler dynamics with changing inertia
    omega_earth_b = R_e_b @ omega_e_e
    omega_b_i_b = omega_b_e_b + omega_earth_b

    # Jet damping torque in Body frame [N·m]
    # m_dot is negative during burn, so (-m_dot) is the positive mass flow rate
    m_flow = -m_dot
    l_e = cfg.jet_damping_arm_m
    moment_jd_b = -m_flow * (l_e ** 2) * np.array([
        0.0,
        omega_b_i_b[1],
        omega_b_i_b[2]
    ])

    omega_dot = np.linalg.solve(
        I,
        moment_b + moment_jd_b
        - np.cross(omega_b_i_b, I @ omega_b_i_b)
        - I_dot @ omega_b_i_b
    ) + np.cross(omega_b_e_b, omega_earth_b)

    return np.concatenate((r_dot, v_dot, q_dot, omega_dot, [m_dot]))



def run_simulation():
    """
    Propagate the 6-DOF state using fixed-step RK4.

    The simulation terminates when:
        - The maximum simulation duration is reached.
        - The state crosses below the assumed ground level.
        - A nonfinite state is detected.
    """

    if cfg.dt_s <= 0 or cfg.duration_s <= 0:
        raise ValueError("Use positive timestep and duration.")

    n_steps = round(cfg.duration_s / cfg.dt_s)

    if n_steps < 1 or not np.isclose(
        n_steps * cfg.dt_s, cfg.duration_s
    ):
        raise ValueError(
            "Duration must be a positive integer multiple of dt_s."
        )

    t = np.linspace(0.0, cfg.duration_s, n_steps + 1)

    states = np.empty((n_steps + 1, 14))
    states[0] = initial_state()

    for i in range(n_steps):

        # Integrate one time step
        states[i + 1] = rk4_step(
            dynamics, t[i], states[i], cfg.dt_s
        )

        # Normalize the attitude quaternion
        states[i + 1, 6:10] = normalized_quaternion(
            states[i + 1, 6:10]
        )

        # Numerical validity check
        if not np.all(np.isfinite(states[i + 1])):
            raise FloatingPointError(
                f"Nonfinite state at integration step {i + 1}"
            )

        # Calculate height above ground
        height = get_height_above_ground(
            states[i + 1, 0:3]
        )

        # Ground crossing check (with numerical tolerance)
        if height < -1e-6:

            print("Simulation terminated: ground crossing.")
            print(f"Crossing detected at t = {t[i + 1]:.3f} s")

            # Return only states before the ground crossing
            return t[:i + 1], states[:i + 1]

    print("Maximum simulation duration reached.")

    return t, states



def plot_results(t, states):
    """Plot state diagnostics in physical units and save one figure."""
    altitude = np.array([ get_height_above_ground(r) for r in states[:, 0:3]])
    speed = np.linalg.norm(states[:, 3:6], axis=1)
    qnorm = np.linalg.norm(states[:, 6:10], axis=1)
    euler_angles = np.array([
        quaternion_to_euler(q) for q in states[:, 6:10]
    ])
    euler_angles_deg = np.rad2deg(euler_angles)
    R_e_enu = enu_to_ecef_matrix(cfg.site_latitude, cfg.site_longitude).T
    # Fixed initial-site ENU basis for short-run displacement diagnostics.
    delta_enu = (states[:, 0:3] - states[0, 0:3]) @ R_e_enu.T

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False})
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.5), constrained_layout=True)
    fig.suptitle("6-DOF reference test | fixed-step RK4 | synthetic inputs",
                 fontsize=15, fontweight="bold")
    colors = ["#2563eb", "#0f766e", "#d97706", "#7c3aed"]

    axes[0, 0].plot(t, altitude, color=colors[0])
    axes[0, 0].set( title="Height above ground",ylabel="Height [m]")
    axes[0, 1].plot(t, speed, color=colors[1])
    axes[0, 1].set(title="Earth-relative speed", ylabel="Speed [m/s]")
    for j, label in enumerate(["East", "North", "Up"]):
        axes[0, 2].plot(t, delta_enu[:, j], label=label, color=colors[j])
    axes[0, 2].set(title="Displacement from initial position", ylabel="Displacement [m]")

    for j, label in enumerate(["Roll", "Pitch", "Yaw"]):
        axes[1, 0].plot(t, euler_angles_deg[:, j], label=label, color=colors[j])
    axes[1, 0].set(title="Euler angles (Body → ECEF)", ylabel="Angle [deg]")
    for j, label in enumerate(["p", "q", "r"]):
        axes[1, 1].plot(t, states[:, 10+j], label=label, color=colors[j])
    axes[1, 1].set(title="Body rates relative to ECEF", ylabel="Angular rate [rad/s]")

    axes[1, 2].plot(t, qnorm - 1.0, color=colors[3])
    axes[1, 2].set(title="Quaternion normalization check", ylabel="Norm − 1")
    axes[1, 2].set_ylim(-1e-14, 1e-14)

    for ax in axes.flat:
        ax.set_xlabel("Time [s]")
        ax.grid(alpha=0.2)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(loc="best", fontsize=8, frameon=False)

    fig.savefig(cfg.plot_filename, dpi=160, bbox_inches="tight")
    if cfg.show_plots:
        plt.show()
    else:
        plt.close(fig)


if __name__ == "__main__":
    time, solution = run_simulation()

    # Evaluate the same inertia tensor used in dynamics at retained states.
    # m_dot is irrelevant to the tensor I itself (only to its derivative).
    inertia_history = np.array([
        get_inertia(m, 0.0)[0] for m in solution[:, 13]
    ])

    print("Integrated states:", len(time))
    print("Initial height [m]:", get_altitude(solution[0, 0:3]))
    print("Final height [m]:", get_altitude(solution[-1, 0:3]))
    print("Maximum quaternion norm error:",
          np.max(np.abs(np.linalg.norm(solution[:, 6:10], axis=1) - 1.0)))
    print(f"Initial mass [kg]: {solution[0, 13]:.6f}")
    print(f"Final mass [kg]:   {solution[-1, 13]:.6f}")
    print(f"Mass consumed [kg]: {solution[0, 13] - solution[-1, 13]:.6f}")
    print("Initial inertia tensor [kg m^2]:")
    print(np.array2string(inertia_history[0], precision=7, suppress_small=True))
    print("Final inertia tensor [kg m^2]:")
    print(np.array2string(inertia_history[-1], precision=7, suppress_small=True))

    plot_results(time, solution)
    visualize_trajectory(
        time,
        solution,
        latitude_deg=cfg.site_latitude,
        longitude_deg=cfg.site_longitude,
        ground_height_m=cfg.site_ground_height_m,
        wind_ecef=cfg.wind_ecef,
        rocket_length_m=5.0,
        follow_vehicle=True,
        dry_mass_kg=cfg.mass_dry_kg,
        inertia_history=inertia_history,
    )
