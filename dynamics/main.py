"""NorthSpace 6-DOF driver. Run with Python 3.11+ alongside the simulation modules.

Expected rocket.toml sections (keep your existing vehicle and environment data):
"""
import tomllib
from pathlib import Path

import numpy as np

from dynamics import state_derivative, euler_to_quaternion, normalize_quaternion
from earth_geometry import geographic_to_ecef, ecef_to_geographic, get_height_above_ground
from ODE_solver import rk4_step
from visualizer import visualize_trajectory


def quaternion_product(a, b):
    """Scalar-first Hamilton product. Apply rotation b, then a."""
    w, u = a[0], a[1:]
    s, v = b[0], b[1:]
    return np.r_[w*s - u @ v, w*v + s*u + np.cross(u, v)]


def initial_state(config):
    site = config["launch_site"]
    ic = config["initial_conditions"]
    lat, lon, alt = site["latitude"], site["longitude"], site["altitude"]
    if not (-90 <= lat <= 90 and -180 <= lon <= 180):
        raise ValueError("Check launch site latitude and longitude in degrees")

    r_site = geographic_to_ecef(lat, lon, alt).reshape(3)
    lat, lon = np.deg2rad([lat, lon])
    c, s = np.cos, np.sin

    # Columns are local east, north and geodetic up expressed in ECEF.
    enu_to_ecef = np.array([
        [-s(lon), -s(lat)*c(lon), c(lat)*c(lon)],
        [ c(lon), -s(lat)*s(lon), c(lat)*s(lon)],
        [    0.0,         c(lat),        s(lat)],
    ])

    # Equivalent rotation Rz(lon + pi/2) Rx(pi/2 - lat).
    q_site = euler_to_quaternion(np.pi/2 - lat, 0.0, lon + np.pi/2)
    q_local = euler_to_quaternion(*ic["orientation"])

    y = np.empty(13)
    y[:3] = r_site + enu_to_ecef @ ic["position"]
    y[3:6] = enu_to_ecef @ ic["velocity"]
    y[6:10] = normalize_quaternion(quaternion_product(q_site, q_local))
    y[10:] = ic["angular_velocity"]
    if not np.isfinite(y).all():
        raise ValueError("Non-finite initial state")
    return y


def simulate(config):
    sim = config["simulation"]
    start, end, dt = sim["t_start"], sim["t_end"], sim["dt"]
    if not np.isfinite([start, end, dt]).all() or dt <= 0 or end <= start:
        raise ValueError("Require finite times, dt > 0 and t_end > t_start")
    if sim.get("method", "RK4").upper() != "RK4":
        raise ValueError("Only RK4 is supported")

    # Shorten the last step if the duration is not a multiple of dt.
    times = np.arange(start, end, dt, dtype=float)
    times = np.append(times[times < end], end)
    states = np.empty((len(times), 13))
    states[0] = initial_state(config)

    ground_altitude = config["launch_site"]["altitude"]
    has_lifted_off = False
    
    for i, t in enumerate(times[:-1]):
        h = times[i+1] - t
        try:
            with np.errstate(divide="raise", invalid="raise", over="raise"):
                y = rk4_step(state_derivative, t, states[i], h, config)
                if not np.isfinite(y).all():
                    raise FloatingPointError("Non-finite RK4 result")
                y[6:10] = normalize_quaternion(y[6:10])
        except (FloatingPointError, ValueError, ZeroDivisionError) as exc:
            raise RuntimeError(f"RK4 step {i} failed at t={t:.9g} s: {exc}") from exc
        states[i+1] = y

        # Ground impact detection
        height = get_height_above_ground(y[:3], ground_altitude)

        if height > 0.01:
            has_lifted_off = True

        if has_lifted_off and height <= 0.0:

            print(f"Ground impact at t = {times[i+1]:.3f} s")

            return times[:i+2], states[:i+2]

    return times, states


def main():
    with Path(__file__).with_name("rocket.toml").open("rb") as file:
        config = tomllib.load(file)

    times, states = simulate(config)

    visualize_trajectory(times, states, config)
    lat, lon, alt = ecef_to_geographic(states[-1, :3])
    print(f"Completed {len(times)-1} steps at t={times[-1]:.6g} s")
    print(f"Final position: {lat:.7f}°, {lon:.7f}°, ellipsoidal height {alt:.2f} m")
    return times, states


if __name__ == "__main__":
    main()
