from pathlib import Path
import tkinter as tk
from tkinter import filedialog, ttk, messagebox

import numpy as np
import matplotlib.pyplot as plt


VARIABLES = {
    # Name: (NorthSpace column, NASA column, comparison unit, NASA unit)
    "Altitude": ("altitude_m", "altitudeMsl_ft", "m", "ft"),
    "ECEF X": ("x_m", "gePosition_ft_X", "m", "ft"),
    "ECEF Y": ("y_m", "gePosition_ft_Y", "m", "ft"),
    "ECEF Z": ("z_m", "gePosition_ft_Z", "m", "ft"),

    "Inertial Omega X": (
        "wx_inertial_radps", "bodyAngularRateWrtEi_deg_s_Roll",
        "rad/s", "deg/s"
    ),
    "Inertial Omega Y": (
        "wy_inertial_radps", "bodyAngularRateWrtEi_deg_s_Pitch",
        "rad/s", "deg/s"
    ),
    "Inertial Omega Z": (
        "wz_inertial_radps", "bodyAngularRateWrtEi_deg_s_Yaw",
        "rad/s", "deg/s"
    ),
}

UNIT_CONVERSIONS = {
    "m": {
        "m": 1.0,
        "ft": 0.3048,
        "km": 1000.0,
        "cm": 0.01,
        "mm": 0.001,
    },
    "rad/s": {
        "rad/s": 1.0,
        "deg/s": np.pi / 180,
    },
}

TIME_UNITS = {
    "s": 1.0,
    "ms": 0.001,
    "min": 60.0,
    "h": 3600.0,
}


def select_files():

    root = tk.Tk()
    root.attributes("-topmost", True)
    root.withdraw()

    base_dir = Path(__file__).parent

    try:
        # Select reference data
        ref_path = filedialog.askopenfilename(
            parent=root,
            title="Select reference case CSV",
            initialdir=base_dir / "cases",
            filetypes=[("CSV files", "*.csv")]
        )

        if not ref_path:
            return None, None

        # Select simulation data
        sim_path = filedialog.askopenfilename(
            parent=root,
            title="Select NorthSpace simulation CSV",
            initialdir=base_dir.parent / "dynamics" / "outputs",
            filetypes=[("CSV files", "*.csv")]
        )

        return ref_path, sim_path

    finally:
        root.destroy()


def get_simulation_data(sim, earth_rotation=True):

    # Keep every original exported column.
    data = {name: sim[name] for name in sim.dtype.names}

    # Inertial rate is only available when the necessary states exist.
    required = ("q0", "q1", "q2", "q3", "wx_radps", "wy_radps", "wz_radps")

    if not all(name in data for name in required):
        return data

    # Simulation exports scalar-first, body-to-ECEF quaternions.
    q = np.column_stack([data["q0"], data["q1"], data["q2"], data["q3"]])
    norms = np.linalg.norm(q, axis=1, keepdims=True)

    if not np.isfinite(q).all() or np.any(norms == 0):
        raise ValueError("Invalid attitude quaternion in simulation CSV.")

    q0, q1, q2, q3 = (q / norms).T

    # Earth angular velocity in ECEF [0, 0, omega_e].
    omega_e = 7.292115e-5 if earth_rotation else 0.0

    # Third column of the ECEF-to-body rotation matrix.
    omega_earth_b_x = omega_e * 2 * (q1*q3 - q0*q2)
    omega_earth_b_y = omega_e * 2 * (q2*q3 + q0*q1)
    omega_earth_b_z = omega_e * (1 - 2*(q1**2 + q2**2))

    # Body-relative-to-inertial angular velocity, in body axes.
    data["wx_inertial_radps"] = data["wx_radps"] + omega_earth_b_x
    data["wy_inertial_radps"] = data["wy_radps"] + omega_earth_b_y
    data["wz_inertial_radps"] = data["wz_radps"] + omega_earth_b_z

    return data


def compare_variable(t_sim, y_sim, t_ref, y_ref):

    if not all(np.isfinite(v).all() for v in (t_sim, y_sim, t_ref, y_ref)):
        raise ValueError("Comparison data contains non-finite values.")

    # Compare only timestamps covered by the simulation.
    # A small tolerance accommodates floating-point roundoff at endpoints.
    eps = 1e-9 * max(1.0, abs(t_sim[0]), abs(t_sim[-1]))
    mask = (t_ref >= t_sim[0] - eps) & (t_ref <= t_sim[-1] + eps)

    if np.count_nonzero(mask) < 2:
        raise ValueError("Insufficient overlapping timestamps.")

    t_error = t_ref[mask]

    # Interpolate simulated data onto reference timestamps.
    y_interp = np.interp(t_error, t_sim, y_sim)

    # Calculate signed error (NorthSpace minus reference).
    error = y_interp - y_ref[mask]

    metrics = {
        "RMSE": np.sqrt(np.mean(error**2)),
        "Max error": np.max(np.abs(error)),
        "Final error": error[-1],
    }

    return t_error, error, metrics


def select_variables(sim_columns, ref_columns):

    root = tk.Tk()
    root.attributes("-topmost", True)
    root.title("Configure Comparison")
    root.resizable(False, False)
    root.lift()
    root.focus_force()

    selected = []
    rows = {}
    settings = {}

    nasa_detected = any(
        item[1] in ref_columns
        for item in VARIABLES.values()
    )

    # Reference time column and unit
    tk.Label(root, text="Reference Time").grid(
        row=0, column=0, padx=10, pady=10
    )

    default_time = "time_s" if "time_s" in ref_columns else (
        "time" if "time" in ref_columns else ""
    )

    time_column = tk.StringVar(value=default_time)

    default_time_unit = "s" if (
        default_time == "time_s"
        or (default_time == "time" and nasa_detected)
    ) else ""

    time_unit = tk.StringVar(value=default_time_unit)

    ttk.Combobox(
        root,
        textvariable=time_column,
        values=list(ref_columns),
        state="readonly",
        width=32
    ).grid(row=0, column=1, padx=10)

    ttk.Combobox(
        root,
        textvariable=time_unit,
        values=list(TIME_UNITS),
        state="readonly",
        width=9
    ).grid(row=0, column=2, padx=10)

    # Used only for the inertial angular-rate conversion.
    # Must match the simulator's environment configuration.
    earth_rotation = tk.BooleanVar(value=True)

    tk.Checkbutton(
        root,
        text="Earth rotation enabled in simulation",
        variable=earth_rotation
    ).grid(row=1, column=0, columnspan=3, sticky="w", padx=10)

    ttk.Separator(root).grid(
        row=2, column=0, columnspan=3,
        sticky="ew", pady=5
    )

    tk.Label(root, text="Variable").grid(row=3, column=0)
    tk.Label(root, text="Reference Column").grid(row=3, column=1)
    tk.Label(root, text="Reference Unit").grid(row=3, column=2)

    # Each row has a selection checkbox, a mapped column and a unit.
    row_number = 4

    for name, (sim_col, nasa_col, unit, nasa_unit) in VARIABLES.items():

        if sim_col not in sim_columns:
            continue

        # Automatic presets for NorthSpace-formatted and NASA CSVs.
        if sim_col in ref_columns:
            default_col = sim_col
            default_unit = unit

        elif nasa_col in ref_columns:
            default_col = nasa_col
            default_unit = nasa_unit

        else:
            default_col = ""
            default_unit = ""

        enabled = tk.BooleanVar(value=bool(default_col))
        ref_column = tk.StringVar(value=default_col)
        ref_unit = tk.StringVar(value=default_unit)

        rows[name] = (enabled, ref_column, ref_unit)

        tk.Checkbutton(
            root,
            text=f"{name} [{unit}]",
            variable=enabled
        ).grid(
            row=row_number, column=0,
            sticky="w", padx=10, pady=5
        )

        column_box = ttk.Combobox(
            root,
            textvariable=ref_column,
            values=list(ref_columns),
            state="readonly",
            width=32
        )

        column_box.grid(row=row_number, column=1, padx=10)

        ttk.Combobox(
            root,
            textvariable=ref_unit,
            values=list(UNIT_CONVERSIONS[unit]),
            state="readonly",
            width=9
        ).grid(row=row_number, column=2, padx=10)

        def column_changed(event, col=ref_column, ref_u=ref_unit,
                           active=enabled, sim_name=sim_col,
                           nasa_name=nasa_col, output_unit=unit,
                           default_nasa_unit=nasa_unit):

            if col.get() == sim_name:
                ref_u.set(output_unit)

            elif col.get() == nasa_name:
                ref_u.set(default_nasa_unit)

            else:
                # The unit of an unfamiliar column is not assumed.
                ref_u.set("")

            active.set(True)

        column_box.bind("<<ComboboxSelected>>", column_changed)

        row_number += 1

    def confirm():

        if not time_column.get() or not time_unit.get():
            messagebox.showwarning(
                "Missing information",
                "Select the reference time column and unit.",
                parent=root
            )
            return

        if not any(enabled.get() for enabled, _, _ in rows.values()):
            messagebox.showwarning(
                "No variables selected",
                "Select at least one variable to compare.",
                parent=root
            )
            return

        for name, (enabled, ref_column, ref_unit) in rows.items():

            if enabled.get() and (not ref_column.get() or not ref_unit.get()):
                messagebox.showwarning(
                    "Missing information",
                    f"Select a column and unit for {name}.",
                    parent=root
                )
                return

        settings["column"] = time_column.get()
        settings["unit"] = time_unit.get()
        settings["earth_rotation"] = earth_rotation.get()

        for name, (enabled, ref_column, ref_unit) in rows.items():

            if enabled.get():

                selected.append({
                    "name": name,
                    "sim_col": VARIABLES[name][0],
                    "ref_col": ref_column.get(),
                    "ref_unit": ref_unit.get(),
                })

        root.destroy()

    tk.Button(
        root,
        text="Compare",
        command=confirm,
        width=20
    ).grid(
        row=row_number, column=0, columnspan=3, pady=15
    )

    root.mainloop()

    return selected, settings


def main():

    ref_path, sim_path = select_files()

    if not ref_path or not sim_path:
        return

    # Load original CSVs.
    ref = np.atleast_1d(np.genfromtxt(ref_path, delimiter=",", names=True))
    sim = np.atleast_1d(np.genfromtxt(sim_path, delimiter=",", names=True))

    if ref.dtype.names is None or sim.dtype.names is None:
        raise ValueError("Both CSV files must contain a header.")

    if "time_s" not in sim.dtype.names:
        raise ValueError("NorthSpace CSV is missing time_s.")

    if len(sim) < 2 or len(ref) < 2:
        raise ValueError("Both files must contain at least two samples.")

    # Determine available simulation columns, including derived inertial rates.
    sim_data = get_simulation_data(sim)

    selected_variables, settings = select_variables(
        sim_data.keys(), ref.dtype.names
    )

    if not selected_variables:
        return

    # Recalculate inertial angular velocities if the user disabled Earth rotation.
    if not settings["earth_rotation"]:
        sim_data = get_simulation_data(sim, earth_rotation=False)

    # Convert reference time to seconds.
    t_sim = sim_data["time_s"]
    t_ref = ref[settings["column"]] * TIME_UNITS[settings["unit"]]

    if (
        not np.isfinite(t_sim).all()
        or not np.isfinite(t_ref).all()
        or np.any(np.diff(t_sim) <= 0)
        or np.any(np.diff(t_ref) <= 0)
    ):
        raise ValueError("Timestamps must be finite and strictly increasing.")

    for variable in selected_variables:

        name = variable["name"]
        sim_col = variable["sim_col"]
        ref_col = variable["ref_col"]
        ref_unit = variable["ref_unit"]

        # Determine comparison unit and convert reference data.
        unit = VARIABLES[name][2]

        y_sim = sim_data[sim_col]
        y_ref = ref[ref_col] * UNIT_CONVERSIONS[unit][ref_unit]

        t_error, error, metrics = compare_variable(
            t_sim, y_sim, t_ref, y_ref
        )

        print(f"\n--- {name} ---")

        for metric, value in metrics.items():
            print(f"{metric}: {value:.6g} {unit}")

        # Trajectory comparison and signed error.
        fig, ax = plt.subplots(2, 1, sharex=True)

        fig.suptitle(name)

        ax[0].plot(t_ref, y_ref, "--", label="Reference")
        ax[0].plot(t_sim, y_sim, label="NorthSpace")
        ax[0].set_ylabel(f"{name} [{unit}]")
        ax[0].legend()
        ax[0].grid()

        ax[1].plot(t_error, error)
        ax[1].axhline(0, color="black", linestyle="--")
        ax[1].set_ylabel(f"Error [{unit}]")
        ax[1].set_xlabel("Time [s]")
        ax[1].grid()

        fig.tight_layout()

    plt.show()


if __name__ == "__main__":
    main()
