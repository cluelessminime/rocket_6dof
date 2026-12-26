# 6-DOF Rocket Simulator

A Python flight dynamics simulator for exploring how a rocket moves and rotates as it burns propellant and travels through the atmosphere. Configure a flight in TOML, replay it in an interactive 3D viewer, and compare the trajectory against reference data.

[Run a simulation](#run-a-simulation) · [Explore the model](#flight-model) · [Check a reference case](#reference-comparison)

## Run a simulation

Use Python 3.13 with Tkinter and a graphical desktop. From the repository root, run these commands in a virtual environment.

```bash
python -m pip install -r requirements.txt
python dynamics/main.py
```

1. Choose [rocket_IJEAST_sim1.toml](dynamics/configs/rocket_IJEAST_sim1.toml) in the file picker for a powered flight.
2. Press **Play** to follow the vehicle. Switch to **Overview** to see the trajectory, or drag **Time step** to inspect the attitude at a particular instant.
3. Open the CSV in [dynamics/outputs](dynamics/outputs) to examine position, velocity, attitude, angular rates and geographic coordinates.

Each run writes a CSV with the configuration’s base name and replaces any previous output with that name. To keep runs side by side, save a copy of the TOML file under a new name before changing it.

To try the viewer with synthetic data, run `python dynamics/visualizer.py --demo`.

## Flight model

The [equations of motion](dynamics/dynamics.py) propagate a 13-component state. Position and velocity use the Earth-centred, Earth-fixed (ECEF) frame. A unit quaternion describes the body’s orientation in ECEF, and three body-axis components describe its angular velocity relative to Earth.

| Component | Implementation |
| --- | --- |
| Initial conditions | Position offsets and velocity in local east, north and up coordinates. The body’s positive Z axis points towards the nose. |
| Environment | Earth rotation, gravity, altitude-dependent atmospheric properties and wind |
| Vehicle | Thrust, propellant depletion, changing centre of mass and inertia |
| Aerodynamics | Lift, drag and centre of pressure from Mach number and angle of attack |
| Integration | Fixed-step fourth-order Runge–Kutta or forward Euler with quaternion normalisation |

The [example configurations](dynamics/configs) include two NESC cases and two rocket scenarios based on the [IJEAST paper](Literature/1476116945-6DOF-Rocket-IJEAST.pdf). The [aerodynamic tables](dynamics/aero_coefficients.py) use approximate readings from the paper’s plots.

## Reference comparison

The bundled NESC 01 simulation starts at 9,144 m with zero Earth-relative velocity. Over the first 30 seconds, its altitude differs from the reference by **0.258 mm RMS** across 301 samples.

| Quantity | RMS error (mm) | Peak absolute error (mm) |
| --- | ---: | ---: |
| Altitude | 0.258 | 0.494 |
| ECEF X | 0.216 | 0.457 |
| ECEF Y | 0.000063 | 0.000211 |
| ECEF Z | 0 | 0 |

To reproduce the comparison, run `python validation/main.py` and select these files in order.

1. Reference — [Atmos_01_sim_01.csv](validation/cases/NESC_01/reference/Atmos_01_sim_01.csv)
2. Simulation — [NESC_01.csv](dynamics/outputs/NESC_01.csv)

Select **Altitude** and **ECEF X, Y, Z**. The tool converts the reference positions from feet to metres, interpolates the simulation onto the reference timestamps and plots the signed errors. Multiply the reported errors in metres by 1,000 to compare with the table.

These figures measure agreement between the two supplied CSV files for this case only. They do not establish the accuracy of the powered-flight scenarios.
