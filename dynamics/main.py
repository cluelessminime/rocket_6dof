"""6-DOF driver. Run with Python 3.11+ alongside the simulation modules.

Expected rocket.toml sections (keep your existing vehicle and environment data):
"""
import tomllib
from pathlib import Path

import numpy as np

import tkinter as tk
from tkinter import filedialog

from dynamics import state_derivative, euler_to_quaternion, normalize_quaternion, quaternion_product
from aero_coefficients import make_aero_sampler
from earth_geometry import geographic_to_ecef, ecef_to_geographic, get_height_above_ground
from ODE_solver import rk4_step, euler_step
from visualizer import visualize_trajectory

def initial_state(config):
    site = config["launch_site"]
    ic = config["initial_conditions"] #in degrees, not radians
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
    q_local = euler_to_quaternion(*np.deg2rad(ic["orientation"]))

    y = np.empty(13)
    y[:3] = r_site + enu_to_ecef @ ic["position"]
    y[3:6] = enu_to_ecef @ ic["velocity"]
    y[6:10] = normalize_quaternion(quaternion_product(q_site, q_local))
    y[10:] = np.deg2rad(ic["angular_velocity"])
    if not np.isfinite(y).all():
        raise ValueError("Non-finite initial state")
    return y


def simulate(config):
    sim = config["simulation"]
    start, end, dt = sim["t_start"], sim["t_end"], sim["dt"]
    if not np.isfinite([start, end, dt]).all() or dt <= 0 or end <= start:
        raise ValueError("Require finite times, dt > 0 and t_end > t_start")
    if not sim.get("method", "RK4").upper() in ["RK4", "EULER"]:
        raise ValueError("Only 'RK4' and 'EULER' are supported")

    # Shorten the last step if the duration is not a multiple of dt.
    times = np.arange(start, end, dt, dtype=float)
    times = np.append(times[times < end], end)
    states = np.empty((len(times), 13))
    states[0] = initial_state(config)

    ground_altitude = config["launch_site"]["altitude"]
    has_lifted_off = False
    
    method = sim.get("method", "RK4").upper()

    solvers = {
        "RK4": rk4_step,
        "EULER": euler_step
    }

    if method not in solvers:
        raise ValueError(f"Unsupported integration method: {method}")

    solver = solvers[method]
    sample = make_aero_sampler(config)
    for i, t in enumerate(times[:-1]):
        h = times[i+1] - t

        try:
            with np.errstate(divide="raise", invalid="raise", over="raise"):
                y = solver(state_derivative, t, states[i], h, sample())
                if not np.isfinite(y).all():
                    raise FloatingPointError(f"Non-finite {method} result")

                y[6:10] = normalize_quaternion(y[6:10])

        except (FloatingPointError, ValueError, ZeroDivisionError) as exc:
            raise RuntimeError(
                f"{method} step {i} failed at t={t:.9g} s: {exc}"
            ) from exc

        states[i+1] = y

        # Ground impact detection
        height = get_height_above_ground(y[:3], ground_altitude)

        if height > 0.01:
            has_lifted_off = True

        if has_lifted_off and height <= 0.0:

            print(f"Ground impact at t = {times[i+1]:.3f} s")

            return times[:i+2], states[:i+2]

    return times, states

def export_simulation(times, states, filename="simulation.csv"):

    output_dir = Path(__file__).parent / "outputs"
    output_dir.mkdir(exist_ok=True)

    # Convert ECEF positions to geographic coordinates
    geographic = np.array([
        ecef_to_geographic(state[:3])
        for state in states
    ])

    # Combine time, states and geographic coordinates
    data = np.column_stack((times, states, geographic))

    header = (
        "time_s,"
        "x_m,y_m,z_m,"
        "vx_mps,vy_mps,vz_mps,"
        "q0,q1,q2,q3,"
        "wx_radps,wy_radps,wz_radps,"
        "latitude_deg,longitude_deg,altitude_m"
    )

    np.savetxt(
        output_dir / filename,
        data,
        delimiter=",",
        header=header,
        comments=""
    )

def select_config():

    config_dir = Path(__file__).parent / "configs"
    config_dir.mkdir(exist_ok=True)

    root = tk.Tk()
    root.withdraw()

    try:
        config_path = filedialog.askopenfilename(
            parent=root,
            title="Select simulation configuration",
            initialdir=config_dir,
            filetypes=[("TOML files", "*.toml")]
        )

        return Path(config_path) if config_path else None

    finally:
        root.destroy()

def main():
    config_path = select_config()

    if config_path is None:
        return

    with config_path.open("rb") as file:
        config = tomllib.load(file)

    times, states = simulate(config)
    export_simulation(times, states, filename=config_path.stem + ".csv")
    visualize_trajectory(times, states, config)
    lat, lon, alt = ecef_to_geographic(states[-1, :3])
    print(f"Completed {len(times)-1} steps at t={times[-1]:.6g} s")
    print(f"Final position: {lat:.7f}°, {lon:.7f}°, ellipsoidal height {alt:.2f} m")
    return times, states


if __name__ == "__main__":
    main()
