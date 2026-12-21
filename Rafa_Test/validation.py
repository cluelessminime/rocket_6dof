"""Diagnostic comparison of two synthetic 6-DOF simulation models.

Run beside config_Rafa.py and dynamics_loop.py (or dynamics_mass.py).
Requires numpy, matplotlib and rocketpy.
This is a numerical benchmark, not an experimentally validated vehicle model.
"""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import config_Rafa as cfg

try:
    import dynamics_loop as sim
except ModuleNotFoundError as exc:
    if exc.name != "dynamics_loop":
        raise
    import dynamics_mass as sim

try:
    from rocketpy import Environment, Rocket, Flight
    from rocketpy.motors import GenericMotor
except ImportError as exc:
    raise ImportError("Install RocketPy: pip install rocketpy") from exc


OUTPUT = Path("rocketpy_comparison")
# Existing illustrative chamber/nozzle dimensions from the original script.
# These are placeholders, not matched inertia or a physical motor design.
CHAMBER_RADIUS = 0.1
CHAMBER_HEIGHT = 1.0
NOZZLE_RADIUS = 0.05


def build_rocketpy_flight():
    env = Environment(latitude=cfg.site_latitude,
                      longitude=cfg.site_longitude,
                      elevation=cfg.site_ground_height_m)

    # Standard atmosphere pressure/temperature with custom constant wind.
    env.set_atmospheric_model(
        type="custom_atmosphere", pressure=None, temperature=None,
        wind_u=float(cfg.wind_ned[1]), wind_v=float(cfg.wind_ned[0]),
    )

    m_prop = float(cfg.mass_wet_kg - cfg.mass_dry_kg)
    if m_prop <= 0 or cfg.mass_dry_kg <= 0:
        raise ValueError("Expected wet mass > dry mass > 0.")

    # A positive bookkeeping mass avoids a massless empty motor.
    # Both dry masses are located at the same origin; total dry mass
    # and specified dry inertia remain unchanged.
    motor_dry = 0.01 * float(cfg.mass_dry_kg)
    motor = GenericMotor(
        thrust_source=float(cfg.thrust_N),
        burn_time=float(cfg.burn_time_s),
        propellant_initial_mass=m_prop,
        chamber_radius=CHAMBER_RADIUS,
        chamber_height=CHAMBER_HEIGHT,
        chamber_position=0.0,
        nozzle_radius=NOZZLE_RADIUS,
        dry_mass=motor_dry,
        center_of_dry_mass_position=0.0,
        dry_inertia=(0.0, 0.0, 0.0),
        nozzle_position=-float(cfg.jet_damping_arm_m),
        interpolation_method="linear",
        coordinate_system_orientation="nozzle_to_combustion_chamber",
    )

    # For the diagonal, axis-aligned dry tensor in the supplied config.
    I = np.asarray(cfg.inertia_dry_kg_m2, dtype=float)
    if I.shape != (3, 3) or not np.allclose(I, np.diag(np.diag(I))):
        raise ValueError("This benchmark expects a diagonal dry inertia tensor.")
    rocket = Rocket(
        radius=float(np.sqrt(cfg.reference_area_m2 / np.pi)),
        mass=float(cfg.mass_dry_kg) - motor_dry,
        inertia=(float(I[1, 1]), float(I[2, 2]), float(I[0, 0])),
        power_off_drag=float(cfg.CD),
        power_on_drag=float(cfg.CD),
        center_of_mass_without_motor=0.0,
        coordinate_system_orientation="tail_to_nose",
    )
    rocket.add_motor(motor, position=0.0)

    flight = Flight(
        rocket=rocket, environment=env, rail_length=0.1,
        inclination=90.0, heading=0.0, max_time=cfg.duration_s,
        max_time_step=cfg.dt_s, terminate_on_apogee=False,
    )
    return flight


def sample(function, t):
    """Sample a RocketPy Function on a common time grid."""
    if callable(function):
        return np.asarray([function(float(ti)) for ti in t], dtype=float)
    return np.full(t.shape, float(function))


def columns(obj, names, t):
    return np.column_stack([sample(getattr(obj, name), t) for name in names])


def summary_row(label, custom, reference):
    d = np.asarray(custom) - np.asarray(reference)
    good = np.isfinite(d)
    if np.any(good):
        rms = np.sqrt(np.mean(d[good] ** 2))
        peak = np.max(np.abs(d[good]))
        print(f"{label:<35} {rms:>14.6g} {peak:>14.6g}")


def extract_metrics(t, states, flight):
    t = np.asarray(t, dtype=float)
    states = np.asarray(states, dtype=float)
    if states.ndim != 2 or states.shape[0] != len(t) or states.shape[1] < 14:
        raise ValueError("Expected the Rafa-Sim 14-element state history.")

    mask = (t >= float(flight.t_initial)) & (t <= float(flight.t_final))
    t = t[mask]
    s = states[mask]
    if len(t) < 3 or np.any(np.diff(t) <= 0):
        raise ValueError("Comparison needs at least three increasing shared times.")

    # Local ENU frame fixed at the original reference point.
    R_enu_ecef = sim.enu_to_ecef_matrix(cfg.site_latitude, cfg.site_longitude)
    pos = (s[:, :3] - states[0, :3]) @ R_enu_ecef
    rp_pos = columns(flight, ("x", "y", "z"), t)
    # Compare local displacement relative to the starting RocketPy solution,
    # rather than treating absolute z as an ENU displacement.
    rp_origin = columns(flight, ("x", "y", "z"),
                        np.asarray([float(flight.t_initial)]))[0]
    rp_pos -= rp_origin

    vel = s[:, 3:6] @ R_enu_ecef
    rp_vel = columns(flight, ("vx", "vy", "vz"), t)
    mass = s[:, 13]
    rp_mass = sample(flight.rocket.total_mass, t)
    altitude = np.asarray([sim.get_height_above_ground(r) for r in s[:, :3]])
    # RocketPy altitude() already returns AGL.
    rp_altitude = sample(flight.altitude, t)

    q = s[:, 6:10]
    rp_q = columns(flight, ("e0", "e1", "e2", "e3"), t)
    body_rates = s[:, 10:13]
    rp_rates = columns(flight, ("w1", "w2", "w3"), t)

    # Use common physically interpretable scalars instead of directly
    # subtracting quaternions or Euler angles from different conventions.
    custom = {
        "Position E [m]": pos[:, 0],
        "Position N [m]": pos[:, 1],
        "Position U [m]": pos[:, 2],
        "Altitude AGL [m]": altitude,
        "Velocity E [m/s]": vel[:, 0],
        "Velocity N [m/s]": vel[:, 1],
        "Velocity U [m/s]": vel[:, 2],
        "Speed [m/s]": np.linalg.norm(vel, axis=1),
        "Mass [kg]": mass,
        "Acceleration magnitude (FD) [m/s²]": np.linalg.norm(
            np.gradient(vel, t, axis=0, edge_order=2), axis=1),
        "Angular-rate magnitude [rad/s]": np.linalg.norm(body_rates, axis=1),
        "Longitudinal body rate [rad/s]": body_rates[:, 0],
        "Quaternion norm": np.linalg.norm(q, axis=1),
    }
    reference = {
        "Position E [m]": rp_pos[:, 0],
        "Position N [m]": rp_pos[:, 1],
        "Position U [m]": rp_pos[:, 2],
        "Altitude AGL [m]": rp_altitude,
        "Velocity E [m/s]": rp_vel[:, 0],
        "Velocity N [m/s]": rp_vel[:, 1],
        "Velocity U [m/s]": rp_vel[:, 2],
        "Speed [m/s]": np.linalg.norm(rp_vel, axis=1),
        "Mass [kg]": rp_mass,
        "Acceleration magnitude (FD) [m/s²]": np.linalg.norm(
            np.gradient(rp_vel, t, axis=0, edge_order=2), axis=1),
        "Angular-rate magnitude [rad/s]": np.linalg.norm(rp_rates, axis=1),
        "Longitudinal body rate [rad/s]": rp_rates[:, 2],
        "Quaternion norm": np.linalg.norm(rp_q, axis=1),
    }

    # Longitudinal axis inclination is independent of the transverse-axis
    # naming convention. Skip if the custom module does not expose its DCM.
    if hasattr(sim, "body_to_ecef_matrix"):
        axis = np.asarray([sim.body_to_ecef_matrix(qi)[:, 0] for qi in q])
        up_component = (axis @ R_enu_ecef)[:, 2]
        custom["Longitudinal inclination [deg]"] = np.degrees(
            np.arcsin(np.clip(up_component, -1.0, 1.0)))
        reference["Longitudinal inclination [deg]"] = sample(
            flight.attitude_angle, t)

    # Use the actual custom inertia function if available. Do not invent
    # an inertia history if a different local dynamics module is used.
    if hasattr(sim, "get_inertia") and all(
        hasattr(flight.rocket, k) for k in ("I_11", "I_22", "I_33")
    ):
        try:
            inertia_c = np.asarray([sim.get_inertia(float(m), 0.0)[0] for m in mass])
            if inertia_c.shape != (len(t), 3, 3):
                raise ValueError("Unexpected custom inertia history shape")
            inertia_r = columns(flight.rocket, ("I_33", "I_11", "I_22"), t)
            for i, label in enumerate(("Longitudinal", "Transverse 1", "Transverse 2")):
                key = f"{label} inertia [kg m²]"
                custom[key] = inertia_c[:, i, i]
                reference[key] = inertia_r[:, i]
        except (AttributeError, TypeError, ValueError) as exc:
            print(f"Skipping inertia comparison: {exc}")
    else:
        print("Skipping inertia comparison: get_inertia or RocketPy inertia functions unavailable.")

    return t, custom, reference


def save_group(t, custom, reference, keys, name, title):
    keys = [k for k in keys if k in custom and k in reference]
    if not keys:
        return
    fig, axes = plt.subplots(len(keys), 2, figsize=(13, 3.0 * len(keys)),
                            squeeze=False, constrained_layout=True)
    fig.suptitle(title, fontweight="bold")
    for row, key in enumerate(keys):
        left, right = axes[row]
        left.plot(t, custom[key], label="Rafa-Sim", lw=1.6)
        left.plot(t, reference[key], "--", label="RocketPy", lw=1.6)
        left.set(title=key, xlabel="Time [s]")
        if row == 0:
            left.legend()
        right.plot(t, custom[key] - reference[key], color="#cc7a19", lw=1.4)
        right.axhline(0, color="0.4", lw=0.7)
        right.set(title=f"Difference: {key}", xlabel="Time [s]")
        for ax in (left, right):
            ax.grid(alpha=0.25)
    fig.savefig(OUTPUT / name, dpi=160)
    if not cfg.show_plots:
        plt.close(fig)


def main():
    OUTPUT.mkdir(exist_ok=True)
    print("Running Rafa-Sim...")
    t, states = sim.run_simulation()
    print("Running RocketPy...")
    flight = build_rocketpy_flight()
    t, c, r = extract_metrics(t, states, flight)

    print("\nCommon comparison interval: {:.3f} to {:.3f} s".format(t[0], t[-1]))
    print("These simulations use different gravity, attitude/reference-point,")
    print("aerodynamic, rail and motor-inertia assumptions.")
    print("The residuals are discrepancies, not verified prediction errors.")
    print(f"Rafa-Sim initial/final mass: {c['Mass [kg]'][0]:.4f} / {c['Mass [kg]'][-1]:.4f} kg")
    print(f"RocketPy initial/final mass: {r['Mass [kg]'][0]:.4f} / {r['Mass [kg]'][-1]:.4f} kg")
    print(f"Maximum sampled AGL (Rafa-Sim / RocketPy): {max(c['Altitude AGL [m]']):.3f} / {max(r['Altitude AGL [m]']):.3f} m")
    print(f"Maximum sampled speed (Rafa-Sim / RocketPy): {max(c['Speed [m/s]']):.3f} / {max(r['Speed [m/s]']):.3f} m/s")
    print(f"\n{'Quantity':<35} {'RMS difference':>14} {'Max abs diff':>14}")
    for key in c:
        summary_row(key, c[key], r[key])

    groups = [
        (["Position E [m]", "Position N [m]", "Position U [m]", "Altitude AGL [m]"],
         "01_position.png", "Position and altitude (common interval)"),
        (["Velocity E [m/s]", "Velocity N [m/s]", "Velocity U [m/s]", "Speed [m/s]",
          "Acceleration magnitude (FD) [m/s²]"],
         "02_velocity.png", "Velocity and finite-difference acceleration"),
        (["Mass [kg]", "Longitudinal inertia [kg m²]", "Transverse 1 inertia [kg m²]",
          "Transverse 2 inertia [kg m²]"],
         "03_mass_inertia.png", "Mass and inertia diagnostics (reference points may differ)"),
        (["Longitudinal inclination [deg]", "Angular-rate magnitude [rad/s]",
          "Longitudinal body rate [rad/s]", "Quaternion norm"],
         "04_attitude.png", "Attitude and numerical-state diagnostics"),
    ]
    for keys, filename, title in groups:
        save_group(t, c, r, keys, filename, title)

    fig, ax = plt.subplots(figsize=(7, 6), constrained_layout=True)
    ax.plot(c["Position E [m]"], c["Position N [m]"], label="Rafa-Sim")
    ax.plot(r["Position E [m]"], r["Position N [m]"], "--", label="RocketPy")
    ax.set(xlabel="East [m]", ylabel="North [m]", title="Local displacement")
    ax.axis("equal")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.savefig(OUTPUT / "05_ground_track.png", dpi=160)

    # Persist the sampled data for separate inspection or spreadsheet use.
    header = ["time_s"]
    cols = [t]
    for key in c:
        safe = key.replace(",", ";")
        header.extend([f"Rafa-Sim {safe}", f"RocketPy {safe}", f"Difference {safe}"])
        cols.extend([c[key], r[key], c[key] - r[key]])
    np.savetxt(OUTPUT / "comparison_data.csv", np.column_stack(cols),
               delimiter=",", header=",".join(header), comments="")
    print(f"\nPlots and sampled data saved in {OUTPUT.resolve()}")
    if cfg.show_plots:
        plt.show()
    else:
        plt.close("all")


if __name__ == "__main__":
    main()
