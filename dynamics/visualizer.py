"""Interactive viewer for a 13-column ECEF state history.

Run python visualization.py alongside main.py and rocket.toml, or call
visualize_trajectory(times, states, config) after simulate(config).
Use --demo for a synthetic test without the simulator.
Body +Z points toward the nose. Positions and tilt use launch-site ENU.
"""

import argparse

import numpy as np
from earth_geometry import *
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, ScalarFormatter, FuncFormatter
from matplotlib.patches import Rectangle
from matplotlib.widgets import Slider, Button
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

WGS84_A = 6378137.0
WGS84_F = 1.0 / 298.257223563
WGS84_E2 = WGS84_F * (2.0 - WGS84_F)

BG = "#101923"
PANEL = "#152431"
WHITE = "#e7f0f7"
MUTED = "#97adbd"
TRAJECTORY = "#5eead4"
ENU_COLORS = ("#fb7185", "#4ade80", "#60a5fa")
BODY_COLORS = ("#fbbf24", "#c084fc", "#22d3ee")


def _line3(artist, xyz):
    artist.set_data_3d(xyz[:, 0], xyz[:, 1], xyz[:, 2])


def _rocket_mesh():
    """Schematic mesh, normalized to unit total length. Nose is body +Z."""
    n = 32
    angles = np.linspace(0, 2*np.pi, n, endpoint=False)
    # Build along X, then cyclically permute to body Z. A painted band and stripe make roll visible.
    stations = [(-0.49, 0.045), (-0.44, 0.067),
                (-0.40, 0.073), (-0.31, 0.073),
                (-0.23, 0.073), (0.20, 0.073),
                (0.30, 0.073), (0.37, 0.058),
                (0.43, 0.032), (0.51, 0.0)]
    rings = [np.column_stack((np.full(n, x),
                              r*np.cos(angles), r*np.sin(angles)))
             for x, r in stations]
    faces, colors = [], []
    palette = np.array([[0.22, 0.28, 0.32],  # nozzle
                        [0.41, 0.49, 0.54],  # engine skirt
                        [0.83, 0.88, 0.89],  # fuselage
                        [0.15, 0.22, 0.27],  # aft band
                        [0.87, 0.91, 0.92],  # primary fuselage
                        [0.70, 0.80, 0.83],  # nose shoulder
                        [0.84, 0.89, 0.90],  # nose
                        [0.88, 0.92, 0.93],
                        [0.91, 0.94, 0.95]])
    for i in range(len(rings)-1):
        for k in range(n):
            j = (k+1) % n
            faces.append(np.array([rings[i][k], rings[i][j],
                                   rings[i+1][j], rings[i+1][k]]))
            # Fixed subtle circumferential shading plus distinct roll stripe.
            shade = 0.84 + 0.16*(0.5 + 0.5*np.cos(angles[k]-0.8))
            color = palette[i]*shade
            if i in (2, 4, 5) and k in (0, 1, 2):
                color = np.array([0.11, 0.52, 0.61])*shade
            colors.append(tuple(color))
    faces.append(rings[0])
    colors.append("#18232b")

    for ang in np.arange(4)*np.pi/2:
        radial = np.array([0., np.cos(ang), np.sin(ang)])
        tangent = np.array([0., -np.sin(ang), np.cos(ang)])
        fin = np.array([[-0.20, 0, 0], [-0.38, 0, 0],
                        [-0.46, 0, 0], [-0.40, 0, 0]], dtype=float)
        fin += np.array([0.073, 0.15, 0.15, 0.073])[:, None]*radial
        a, b = fin+0.006*tangent, fin-0.006*tangent
        faces.extend([a, b])
        colors.extend(["#97b2c1", "#6f8c9d"])
        for j in range(len(fin)):
            k = (j+1) % len(fin)
            faces.append(np.array([a[j], a[k], b[k], b[j]]))
            colors.append("#506a79")
    return [face[:, [1, 2, 0]] for face in faces], colors


def _clip_track(path, low, high):
    """Clip line segments to the visible 3D box (keeps lines inside camera)."""
    path = np.asarray(path)
    if len(path) < 2:
        if len(path) and np.all((path[0] >= low) & (path[0] <= high)):
            return path
        return np.empty((0, 3))
    a, d = path[:-1], np.diff(path, axis=0)
    enter = np.zeros(len(a))
    leave = np.ones(len(a))
    valid = np.ones(len(a), dtype=bool)
    for j in range(3):
        fixed = np.abs(d[:, j]) < 1e-14
        valid &= ~(fixed & ((a[:, j] < low[j]) | (a[:, j] > high[j])))
        movable = ~fixed
        t1 = np.zeros(len(a))
        t2 = np.ones(len(a))
        t1[movable] = (low[j]-a[movable, j])/d[movable, j]
        t2[movable] = (high[j]-a[movable, j])/d[movable, j]
        enter = np.maximum(enter, np.minimum(t1, t2))
        leave = np.minimum(leave, np.maximum(t1, t2))
    valid &= enter <= leave
    if not np.any(valid):
        return np.empty((0, 3))
    start = a[valid]+enter[valid, None]*d[valid]
    end = a[valid]+leave[valid, None]*d[valid]
    output = np.full((len(start), 3, 3), np.nan)
    output[:, 0], output[:, 1] = start, end
    return output.reshape(-1, 3)


def _style_scene(ax):
    ax.set_facecolor(PANEL)
    ax.set_xlabel("East [m]", color=MUTED, labelpad=10)
    ax.set_ylabel("North [m]", color=MUTED, labelpad=10)
    ax.set_zlabel("Up [m]", color=MUTED, labelpad=7)
    ax.tick_params(colors=MUTED, labelsize=9, pad=2)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_pane_color((0.07, 0.13, 0.18, 0.75))
        axis.line.set_color("#547080")
        axis._axinfo["grid"]["color"] = (0.32, 0.43, 0.51, 0.30)
        axis.set_major_locator(MaxNLocator(nbins=5))
        formatter = ScalarFormatter(useOffset=False)
        formatter.set_scientific(False)
        axis.set_major_formatter(formatter)
    ax.set_box_aspect((1, 1, 1), zoom=1.15)
    ax.view_init(elev=22, azim=-57)


def _aero_history(t, y, config, wind):
    """Reconstruct loads at saved states, using the solver's body +Z convention."""
    import aero_coefficients as ac
    from mass_inertia import instant_cg, instant_cg_f, instant_cg_o
    if config["environment"]["enable_variable_atmosphere"]:
        from atmosphere import get_atmosphere
    noisy = config["aerodynamics"].get("enable_fluctuations", False)
    sample = ac.make_aero_sampler(config) if noisy else lambda: config
    m, c = config["mass"], config["cg"]
    f0, o0 = m["m_f_init"], m["m_o_init"]
    area = config["geometry"]["S_ref"]
    rows = []
    for i, (time, state) in enumerate(zip(t, y)):
        # The last state has no next integration step. Reuse the last step's noise.
        if i == 0 or i < len(t)-1:
            cfg = sample()
        frac = max(0., 1-m["m_dot_p"]*time/(f0+o0)) if f0+o0 else 0.
        f, o = f0*frac, o0*frac
        cf = instant_cg_f(f, f0, c["cg_f_init"], c["cg_f_final"]) if f0 else 0.
        co = instant_cg_o(o, o0, c["cg_o_init"], c["cg_o_final"]) if o0 else 0.
        cg = instant_cg(m["m_s"], f, o, c["cg_s"], cf, co)
        v = state[3:6] - wind
        speed = np.linalg.norm(v)
        if speed <= 1e-9:
            rows.append([cg, np.nan, 0., 0., np.nan, *np.zeros(6)])
            continue
        temp, rho = 288.15, 1.225
        if config["environment"]["enable_variable_atmosphere"]:
            altitude = get_altitude(state[:3])
            if altitude < 0 and i == len(t)-1:
                import warnings
                warnings.warn("Final point below sea level. Using sea-level atmosphere there.")
                altitude = 0.
            temp, _, rho = get_atmosphere(altitude)
        unit = v / speed
        nose = body_to_ecef(state[6:10])[:, 2]
        cosine = unit @ nose
        normal = nose - cosine * unit
        sine = np.linalg.norm(normal)
        alpha = np.arctan2(sine, cosine)
        mach = speed / np.sqrt(1.4*287.05*temp)
        q = .5*rho*speed**2
        if area == 0:
            cl, cd, arm = 0., 0., np.nan
        else:
            cl, cd, arm = ac.get_aero_coefficients(mach, alpha, cfg)
        lift = q*area*cl*normal/sine if sine > 1e-10 else np.zeros(3)
        drag = -q*area*cd*unit
        rows.append([cg, arm, mach, q, np.degrees(alpha), *lift, *drag])
    return np.asarray(rows)


def _aero_panel(fig, card, ax, t, data, rotation, length, slider):
    """Plot force and arm histories. Coordinates and vectors are in site ENU."""
    lift_color, drag_color, cp_color = "#54dbff", "#ff946c", "#e2adff"
    cg, arm, mach, q, alpha = data[:, :5].T
    vectors = data[:, 5:].reshape(-1, 2, 3) @ rotation
    forces = np.linalg.norm(vectors, axis=2)
    peak = float(forces.max())
    panel = card([.023, .205, .24, .665])
    def label(x, y, s, color=MUTED, size=9, **kw):
        return panel.text(x, y, s, color=color, fontsize=size,
                          transform=panel.transAxes, va="center", **kw)
    label(.07, .95, "AERODYNAMIC LOADS", weight="bold")
    values = []
    for x, name, color in [(0.07, "Lift", lift_color), (.54, "Drag", drag_color)]:
        label(x, .88, name, color, 10, weight="bold")
        values.append(label(x, .827, "", WHITE, 12, weight="bold"))
    cursors, plots = [], []
    def plot(bottom, height, curves):
        a = fig.add_axes([.065, bottom, .184, height], facecolor=PANEL)
        plots.append(a)
        for series, color in curves:
            a.plot(t, series, color=color, lw=1.45)
        a.set_xlim(t[0], t[-1] if len(t)>1 else t[0]+1)
        a.tick_params(colors=MUTED, labelsize=8, length=0, pad=4)
        a.xaxis.set_major_locator(MaxNLocator(4))
        a.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}s"))
        a.yaxis.set_major_locator(MaxNLocator(3))
        a.grid(color=MUTED, alpha=.17)
        for spine in a.spines.values():
            spine.set_visible(False)
        cursors.append(a.axvline(t[0], color=WHITE, lw=1, ls="--"))
    plot(.605, .112, [(forces[:,0], lift_color), (forces[:,1], drag_color)])
    label(.07, .513, "CP relative to CG", cp_color, 10, weight="bold")
    distance = label(.07, .46, "", WHITE, 11, weight="bold")
    plot(.378, .101, [(arm, cp_color)])
    label(.07, .205, "Arm in metres  ·  positive forward", size=8)
    info = label(.07, .13, "", WHITE, 9, family="monospace", linespacing=1.6)
    status = label(.07, .043, "", cp_color, 8, weight="bold")
    def seek(event):
        if event.inaxes in plots and event.xdata is not None and event.button == 1:
            slider.set_val(int(np.argmin(abs(t-event.xdata))))
    fig.canvas.mpl_connect("button_press_event", seek)
    ax.computed_zorder = False
    ax.set_box_aspect((1,1,1), zoom=.87)
    artists = []
    def update(k, p, nose, visible):
        for artist in artists:
            artist.remove()
        artists.clear()
        for cursor in cursors:
            cursor.set_xdata([t[k]]*2)
        for value, force in zip(values, forces[k]):
            value.set_text(f"{force:.4g} N")
        d = arm[k]
        valid = np.isfinite(d)
        distance.set_text(
            f"{abs(d):.4g} m {'forward' if d>=0 else 'aft'}"
            if valid else "CP unavailable"
        )
        aoa = f"{alpha[k]:.2f}°" if np.isfinite(alpha[k]) else "—"
        info.set_text(f"Mach {mach[k]:.3f}    α {aoa}\nDynamic pressure {q[k]/1000:.3g} kPa")
        off = valid and not 0 <= cg[k]+d <= length
        status.set_text("CP outside vehicle" if off else ("High incidence (>10°)" if alpha[k]>10 else ""))
        if not visible:
            return
        def dot(at, col, style):
            artists.append(ax.plot(*at, style, color=col, ms=7, mec=BG, zorder=19)[0])
        dot(p, WHITE, "o")
        if not valid:
            return
        cp = p + d*nose
        limits = np.array([ax.get_xlim(), ax.get_ylim(), ax.get_zlim()])
        if np.any((cp < limits[:,0]) | (cp > limits[:,1])):
            status.set_text(("CP outside vehicle" if off else "CP off screen") + " · Zoom out")
            return
        artists.append(ax.plot(*np.stack([p, cp]).T, "--", lw=1.4, color=cp_color, zorder=12)[0])
        dot(cp, cp_color, "D")
        for vec, color in zip(vectors[k], (lift_color, drag_color)):
            if np.linalg.norm(vec)>1e-12:
                artists.append(ax.quiver(*cp, *(vec*(.58*length/peak)), color=color,
                                         linewidth=2.7, arrow_length_ratio=.22, zorder=16))
    return update, peak


def _render(time, states, latitude_deg, longitude_deg,
                         ground_height_m=0.0, show=True, save_path=None,
                         initial_index=0, wind_ecef=None,
                         rocket_length_m=5.0, view_width_lengths=1.9,
                         follow_vehicle=True, dry_mass_kg=None,
                         inertia_history=None, aero=None):
    """Render one ENU flight scene; return (figure, time-slider).

    The default follow camera moves with the rocket. Zoom changes the camera
    width in displayed rocket lengths. Overview fits the entire flight and
    site. The ENU arrows at the vehicle are a translated reference triad:
    they have the same fixed orientation as the ENU axes at the site.

    A 14th state column supplies measured/simulated mass history. Optionally
    pass dry_mass_kg to display propellant remaining, and inertia_history as (N,3,3)
    or a constant (3,3) matrix, already calculated by the dynamics code.
    No mass or inertia dynamics are inferred by this viewer.

    Positions and path are in metres, but the rocket model is illustrative.
    Wind is a prescribed ECEF-relative vector (an arrow shows its direction,
    not an equivalent position or a physically scaled length).
    """
    t = np.asarray(time, dtype=float)
    y = np.asarray(states, dtype=float)
    if (t.ndim != 1 or y.ndim != 2 or y.shape[0] != len(t)
            or y.shape[1] not in (13, 14) or len(t) == 0):
        raise ValueError("Expected time (N,) and states (N,13) or (N,14), N >= 1.")
    if not np.all(np.isfinite(t)) or not np.all(np.isfinite(y)):
        raise ValueError("Time and states must be finite.")
    if np.any(np.diff(t) <= 0):
        raise ValueError("Time must be strictly increasing.")
    if np.any(np.linalg.norm(y[:, 6:10], axis=1) <= 0):
        raise ValueError("All orientation quaternions must have nonzero norm.")
    if not np.all(np.isfinite([latitude_deg, longitude_deg, ground_height_m])):
        raise ValueError("Site coordinates and height must be finite.")
    if not np.isfinite(rocket_length_m) or rocket_length_m <= 0:
        raise ValueError("rocket_length_m must be positive.")
    if not np.isfinite(view_width_lengths) or not 1.8 <= view_width_lengths <= 30:
        raise ValueError("view_width_lengths must be between 1.8 and 30.")

    mass_history = y[:, 13] if y.shape[1] == 14 else None
    if mass_history is not None and np.any(mass_history <= 0):
        raise ValueError("Recorded total mass must be positive.")
    dry = None if dry_mass_kg is None else float(dry_mass_kg)
    if dry is not None and (not np.isfinite(dry) or dry <= 0):
        raise ValueError("dry_mass_kg must be positive and finite.")
    inertia = None
    if inertia_history is not None:
        inertia = np.asarray(inertia_history, dtype=float)
        if inertia.shape == (3, 3):
            inertia = np.broadcast_to(inertia, (len(t), 3, 3))
        if inertia.shape != (len(t), 3, 3) or not np.all(np.isfinite(inertia)):
            raise ValueError("inertia_history must be finite and shaped (N,3,3) or (3,3).")

    L = float(rocket_length_m)
    R_enu_e = enu_to_ecef(latitude_deg, longitude_deg)
    site_e = site_ecef(latitude_deg, longitude_deg, ground_height_m)
    positions = (y[:, :3]-site_e) @ R_enu_e
    velocities = y[:, 3:6] @ R_enu_e
    wind = np.zeros(3) if wind_ecef is None else np.asarray(wind_ecef, dtype=float)
    if wind.shape != (3,) or not np.all(np.isfinite(wind)):
        raise ValueError("wind_ecef must be a finite 3-element vector.")
    wind_enu = R_enu_e.T @ wind
    wind_enu[np.abs(wind_enu) < 1e-12] = 0
    wind_speed = np.linalg.norm(wind_enu)
    N = len(t)
    k0 = int(np.clip(initial_index, 0, N-1))

    fig = plt.figure(figsize=(16 if aero is not None else 14, 9.3), facecolor=BG)
    fig.text(0.055, 0.94, "NORTHSPACE", color=WHITE, fontsize=22,
             fontweight="bold")
    fig.text(0.055, 0.90, "3D flight viewer  /  Local ENU frame  /  Drag to orbit",
             color=MUTED, fontsize=11)
    mode_text = fig.text(0.69, 0.94, "", color=TRAJECTORY, fontsize=11,
                         fontweight="bold", ha="right")

    ax = fig.add_axes([.267,.205,.44,.665] if aero is not None else [0.035, 0.205, 0.66, 0.665], projection="3d")
    _style_scene(ax)

    # Live 3D scene: all elements use the same local coordinates.
    marker, = ax.plot([], [], [], "o", ms=6, color=WHITE, zorder=10)
    future, = ax.plot([], [], [], color="#4d8587", linewidth=1.2, alpha=0.55)
    trail, = ax.plot([], [], [], color=TRAJECTORY, linewidth=2.5)
    site, = ax.plot([], [], [], marker="o", color="#fbbf24", ms=5,
                    markeredgecolor=WHITE, linestyle="none")
    site_label = ax.text(0, 0, 0, " Site", color="#fbbf24", fontsize=9)
    ground = Poly3DCollection([], facecolors="#315556", edgecolors="#739393",
                              alpha=0.11, linewidth=0.8)
    ax.add_collection3d(ground)

    faces, colors = _rocket_mesh()
    mesh = Poly3DCollection(faces, facecolors=colors, edgecolors="none",
                            alpha=1.0)
    ax.add_collection3d(mesh)

    # Keep vector artists separate so users can inspect both coordinate frames.
    enu_lines = [ax.plot([], [], [], color=c, lw=1.7, linestyle="--")[0]
                 for c in ENU_COLORS]
    body_lines = [ax.plot([], [], [], color=c, lw=2.3)[0]
                  for c in BODY_COLORS]
    enu_labels = [ax.text(0, 0, 0, label, color=c, fontweight="bold", fontsize=10)
                  for label, c in zip(("E", "N", "U"), ENU_COLORS)]
    body_labels = [ax.text(0, 0, 0, label, color=c, fontweight="bold", fontsize=10)
                   for label, c in zip(("+X_B", "+Y_B", "+Z_B"), BODY_COLORS)]
    wind_artist = []

    # Right-column telemetry: keep the one close-up 3D scene, and add
    # diagnostic charts without creating a second camera.
    def card(rect):
        obj = fig.add_axes(rect, facecolor=PANEL)
        obj.set_xticks([])
        obj.set_yticks([])
        for spine in obj.spines.values():
            spine.set_visible(False)
        return obj

    panel = card([0.71, 0.585, 0.265, 0.285])
    panel.text(0.06, 0.92, "FLIGHT STATE", color=MUTED, fontsize=9,
               weight="bold", transform=panel.transAxes, va="top")
    clock = panel.text(0.94, 0.95, "", color=WHITE, fontsize=19,
                       weight="bold", transform=panel.transAxes,
                       va="top", ha="right")
    telemetry = panel.text(0.06, 0.74, "", color=WHITE, fontsize=10,
                           family="monospace", va="top",
                           linespacing=1.38, transform=panel.transAxes)
    panel.plot([0.06, 0.94], [0.20, 0.20], color="#34505e",
               transform=panel.transAxes, linewidth=0.8)
    panel.text(0.06, 0.12, "Dashed ENU:", color=MUTED, fontsize=8,
               transform=panel.transAxes, va="center")
    for x, name, c in zip((0.31, 0.37, 0.43), ("E", "N", "U"), ENU_COLORS):
        panel.text(x, 0.12, name, color=c, fontsize=9, weight="bold",
                   transform=panel.transAxes, va="center")
    panel.text(0.52, 0.12, "Solid body:", color=MUTED, fontsize=8,
               transform=panel.transAxes, va="center")
    for x, name, c in zip((0.74, 0.81, 0.88), ("X", "Y", "Z"), BODY_COLORS):
        panel.text(x, 0.12, name, color=c, fontsize=9, weight="bold",
                   transform=panel.transAxes, va="center")

    mass_panel = card([0.71, 0.336, 0.265, 0.239])
    mass_panel.text(0.06, 0.94, "MASS HISTORY", color=MUTED, fontsize=9,
                    weight="bold", transform=mass_panel.transAxes, va="top")
    mass_value = mass_panel.text(0.94, 0.95, "", color=WHITE, fontsize=13,
                                 weight="bold", ha="right", va="top",
                                 transform=mass_panel.transAxes)
    mass_marker = mass_cursor = fuel_fill = fuel_text = None
    if mass_history is not None:
        mass_ax = fig.add_axes([0.777, 0.405, 0.185, 0.116], facecolor=PANEL)
        mass_ax.plot(t, mass_history, color=TRAJECTORY, linewidth=1.9)
        mass_cursor = mass_ax.axvline(t[k0], color=MUTED, lw=0.8, linestyle="--")
        mass_marker, = mass_ax.plot([t[k0]], [mass_history[k0]], "o",
                                    ms=5, color=TRAJECTORY, markeredgecolor=WHITE)
        mass_ax.set_ylabel("kg", color=MUTED, fontsize=8, labelpad=3)
        mass_ax.tick_params(colors=MUTED, labelsize=8, length=2, pad=2)
        mass_ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
        mass_ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g} s"))
        mass_ax.yaxis.set_major_locator(MaxNLocator(nbins=3))
        mass_ax.grid(alpha=.22, color=MUTED, lw=.5)
        for side in ("top", "right"):
            mass_ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            mass_ax.spines[side].set_color("#547080")
        if len(t) == 1:
            mass_ax.set_xlim(t[0]-.5, t[0]+.5)
        if np.ptp(mass_history) < 1e-8:
            pad = max(0.01, mass_history[0]*0.01)
            mass_ax.set_ylim(mass_history[0]-pad, mass_history[0]+pad)
        if dry is not None:
            mass_panel.add_patch(Rectangle((0.06, 0.055), 0.88, 0.065,
                                           transform=mass_panel.transAxes,
                                           facecolor="#304652", edgecolor="none"))
            fuel_fill = Rectangle((0.06, 0.055), 0.88, 0.065,
                                  transform=mass_panel.transAxes,
                                  facecolor=TRAJECTORY, edgecolor="none")
            mass_panel.add_patch(fuel_fill)
            fuel_text = mass_panel.text(0.06, 0.17, "", color=WHITE,
                                        fontsize=9, va="center",
                                        transform=mass_panel.transAxes)
        else:
            mass_panel.text(0.06, 0.09, "Pass dry_mass_kg for propellant remaining",
                            color=MUTED, fontsize=8, transform=mass_panel.transAxes)
    else:
        mass_panel.text(0.06, 0.58, "No mass state in this history.",
                        color=MUTED, fontsize=10, transform=mass_panel.transAxes)

    inertia_panel = card([0.71, 0.205, 0.265, 0.12])
    inertia_panel.text(0.06, 0.93, "INERTIA TENSOR  [kg m²]" if inertia is not None else "BODY TO ECEF QUATERNION", color=MUTED,
                       fontsize=9, weight="bold", va="top",
                       transform=inertia_panel.transAxes)
    inertia_text = inertia_panel.text(0.06, 0.68, "", color=WHITE,
                                      family="monospace", fontsize=8, va="top",
                                      linespacing=1.27,
                                      transform=inertia_panel.transAxes)

    footer = fig.text(0.055, 0.025,
             f"Illustrative rocket length: {L:g} m  ·  ENU triad translated to rocket"
             "  ·  Up = site tangent-frame height  ·  Vectors show directions",
             color=MUTED, fontsize=8)

    time_ax = fig.add_axes([0.13, 0.106, 0.62, 0.028], facecolor=PANEL)
    slider = Slider(time_ax, "Time step", 0, max(1, N-1), valinit=k0,
                    valstep=1, color=TRAJECTORY,
                    handle_style={"facecolor": WHITE, "edgecolor": TRAJECTORY})
    slider.label.set_color(WHITE)
    slider.valtext.set_visible(False)
    zoom_ax = fig.add_axes([0.13, 0.061, 0.42, 0.024], facecolor=PANEL)
    zoom = Slider(zoom_ax, "View width", 1.8, 30, valinit=view_width_lengths,
                  valstep=0.1, valfmt="%.1f × L", color="#7998a8")
    zoom.label.set_color(WHITE)
    zoom.valtext.set_color(MUTED)

    play_ax = fig.add_axes([0.79, 0.101, 0.17, 0.036])
    play = Button(play_ax, "Play", color=PANEL, hovercolor="#29485b")
    mode_ax = fig.add_axes([0.79, 0.051, 0.17, 0.036])
    mode = Button(mode_ax, "Overview", color=PANEL, hovercolor="#29485b")
    for button in (play, mode):
        button.label.set_color(WHITE)
        button.label.set_fontsize(10)

    frames = [aero is None]
    if aero is not None:
        axes_button = Button(fig.add_axes([.61,.055,.15,.035]), "Show axes", color=PANEL, hovercolor="#29485b")
        axes_button.label.set_color(WHITE)
        def toggle_axes(event):
            frames[0] = not frames[0]
            axes_button.label.set_text("Hide axes" if frames[0] else "Show axes")
            update(slider.val)
        axes_button.on_clicked(toggle_axes)
        fig._axes_button = axes_button
        draw_loads, peak = _aero_panel(fig, card, ax, t, aero, R_enu_e, L, slider)
        footer.set_text(f"White circle = CG    ·    Purple diamond = CP    ·    Peak force {peak:.4g} N = 0.58 rocket lengths    ·    Click either chart to seek    ·    Increase view width for distant CP")
    follow = [bool(follow_vehicle)]
    playing = [False]
    timer = fig.canvas.new_timer(interval=40)

    pmin = np.minimum(positions.min(axis=0), np.zeros(3))
    pmax = np.maximum(positions.max(axis=0), np.zeros(3))
    overview_centre = (pmax+pmin)/2
    overview_span = max(float(np.max(pmax-pmin))*1.18, 2.6*L)

    def update(value):
        k = min(int(value), N-1)
        p = positions[k]
        R_b_enu = R_enu_e.T @ body_to_ecef(y[k, 6:10])
        width = float(zoom.val)*L if follow[0] else overview_span
        centre = p if follow[0] else overview_centre
        low, high = centre-width/2, centre+width/2
        ax.set(xlim=(low[0], high[0]), ylim=(low[1], high[1]),
               zlim=(low[2], high[2]))

        # Clip both past and future paths to the active camera cube.
        _line3(trail, _clip_track(positions[:k+1], low, high))
        _line3(future, _clip_track(positions[k:], low, high))
        origin = p
        if aero is not None:
            origin = p + (.49*L-aero[k,0])*R_b_enu[:,2]
        mesh.set_verts([origin + L*(face @ R_b_enu.T) for face in faces])

        # At flight scale use a marker when the model would be subpixel.
        compact = width > 60*L
        if aero is not None:
            draw_loads(k, p, R_b_enu[:,2], not compact)
        marker.set_visible(compact)
        _line3(marker, p[None, :])
        mesh.set_visible(not compact)
        for artist in enu_lines + body_lines + enu_labels + body_labels:
            artist.set_visible(not compact and frames[0])

        # Two coincident origins at rocket centre, distinct lengths/line styles.
        for j in range(3):
            end_enu = p + 0.48*L*np.eye(3)[:, j]
            end_body = p + 0.73*L*R_b_enu[:, j]
            _line3(enu_lines[j], np.vstack((p, end_enu)))
            _line3(body_lines[j], np.vstack((p, end_body)))
            enu_labels[j].set_position_3d(tuple(end_enu))
            body_labels[j].set_position_3d(tuple(end_body))

        # In a follow camera, the site appears only when it is inside the view.
        site_visible = np.all(low <= 0) and np.all(high >= 0)
        _line3(site, np.zeros((1, 3)) if site_visible else np.empty((0, 3)))
        site_label.set_visible(site_visible)
        if low[2] <= 0 <= high[2]:
            plane = np.array([[low[0], low[1], 0], [high[0], low[1], 0],
                              [high[0], high[1], 0], [low[0], high[1], 0]])
            ground.set_verts([plane])
        else:
            ground.set_verts([])

        for artist in wind_artist:
            artist.remove()
        wind_artist.clear()
        if wind_speed > 1e-10:
            # Offset wind glyph below CoM so it doesn't hide the ENU arrows.
            start = p + np.array([0., 0., -0.58*L])
            wind_artist.append(ax.quiver(*start, *(0.30*L*wind_enu/wind_speed),
                                           color=WHITE, linewidth=1.6,
                                           arrow_length_ratio=0.16,
                                           linestyle="--"))

        v = velocities[k]
        omega = y[k, 10:13]
        # Tilt is the angle between body +Z and site Up.
        tilt = np.degrees(np.arccos(np.clip(R_b_enu[2, 2], -1, 1)))
        clock.set_text(f"{t[k]:.2f} s")
        telemetry.set_text(
            f"E {p[0]:10.2f} m\nN {p[1]:10.2f} m\nU {p[2]:10.2f} m\n"
            f"Speed {np.linalg.norm(v):8.2f} m/s  Tilt {tilt:5.1f}°\n"
            f"p {omega[0]:+7.3f}  q {omega[1]:+7.3f}  r {omega[2]:+7.3f}\n"
            "Body rates [rad/s]"
            + (f"  Wind {wind_speed:.2f} m/s" if wind_ecef is not None else ""))

        if mass_history is not None:
            m = mass_history[k]
            mass_value.set_text(f"{m:.2f} kg")
            mass_marker.set_data([t[k]], [m])
            mass_cursor.set_xdata([t[k], t[k]])
            if dry is not None:
                fuel0 = max(mass_history[0]-dry, 0.0)
                fuel = max(m-dry, 0.0)
                fraction = np.clip(fuel/fuel0, 0.0, 1.0) if fuel0 > 0 else 0.0
                fuel_fill.set_width(0.88*fraction)
                fuel_text.set_text(f"Propellant: {fuel:.2f} / {fuel0:.2f} kg  ({100*fraction:.1f}%)")

        if inertia is not None:
            inertia_text.set_text("\n".join(
                "[ " + "  ".join(f"{entry: .3e}" for entry in row) + " ]"
                for row in inertia[k]))
        else:
            w, x, yy, z = y[k, 6:10]
            inertia_text.set_text(f"w {w:+.6f}    x {x:+.6f}\ny {yy:+.6f}    z {z:+.6f}")
        mode_text.set_text("FOLLOW CAMERA" if follow[0] else "TRAJECTORY OVERVIEW")
        fig.canvas.draw_idle()

    slider.on_changed(update)
    zoom.on_changed(lambda _value: update(slider.val))

    def toggle_camera(_event):
        follow[0] = not follow[0]
        mode.label.set_text("Overview" if follow[0] else "Follow rocket")
        zoom.set_active(follow[0])
        update(slider.val)

    mode.on_clicked(toggle_camera)
    mode.label.set_text("Overview" if follow[0] else "Follow rocket")
    zoom.set_active(follow[0])

    def stop():
        playing[0] = False
        timer.stop()
        play.label.set_text("Play")
        fig.canvas.draw_idle()

    def playback_step():
        if not playing[0]:
            return
        k = int(slider.val)
        # Render only a reasonable number of frames for large histories.
        stride = max(1, int(np.ceil((N-1)/350)))
        if k >= N-1:
            stop()
            return
        slider.set_val(min(k+stride, N-1))

    def toggle_play(_event):
        if N <= 1:
            return
        if playing[0]:
            stop()
        else:
            if slider.val >= N-1:
                slider.set_val(0)
            playing[0] = True
            play.label.set_text("Pause")
            timer.start()
            fig.canvas.draw_idle()

    timer.add_callback(playback_step)
    play.on_clicked(toggle_play)
    if N == 1:
        slider.set_active(False)
        play.set_active(False)
    fig.canvas.mpl_connect("close_event", lambda _event: timer.stop())
    fig._northspace_widgets = (slider, zoom, play, mode, timer)
    update(k0)

    if save_path is not None:
        fig.savefig(save_path, dpi=150, facecolor=BG)
    if show:
        plt.show()
    return fig, slider


def visualize_trajectory(times, states, config, *, inertia_history=None,
                         wind_ecef=None, rocket_length_m=None, **options):
    """Reconstruct loads at saved times. Pass show_aero=False for the original layout.
    Assumes tail-based CG stations and positive aft d_CoP. Seeded replay requires
    one make_aero_sampler draw per step and the complete unmodified state history.
    """
    site = config["launch_site"]
    y = np.asarray(states, dtype=float)
    mass = config.get("mass", {})
    if y.ndim == 2 and y.shape[1] == 13 and mass:
        from mass_inertia import instant_mass
        oxidizer = mass.get("m_o_init", mass.get("m_init_o"))
        fuel = mass.get("m_f_init", mass.get("m_init_f"))
        if oxidizer is None or fuel is None:
            raise ValueError("Missing oxidizer or fuel mass in [mass]")
        total = [instant_mass(t, mass["m_s"], oxidizer + fuel, mass["m_dot_p"])
                 for t in times]
        y = np.column_stack((y, total))

    if rocket_length_m is None:
        rocket_length_m = config.get("geometry", {}).get("L_ref", 5.0)
    if wind_ecef is not None:
        wind_ecef = np.asarray(wind_ecef).reshape(3)
    aero = None
    if options.pop("show_aero", True) and "aerodynamics" in config:
        if wind_ecef is None and config["environment"]["enable_wind"]:
            from wind import get_wind
            wind_ecef = get_wind(config).reshape(3)
        aero = _aero_history(times, y, config, np.zeros(3) if wind_ecef is None else wind_ecef)
    return _render(times, y, site["latitude"], site["longitude"], site["altitude"],
                   dry_mass_kg=mass.get("m_s"), rocket_length_m=rocket_length_m,
                   inertia_history=inertia_history, wind_ecef=wind_ecef, aero=aero, **options)


def _demo():
    """Synthetic plotting fixture; not a physical or optimized trajectory."""
    latitude_deg, longitude_deg = 38.448, -122.4194
    R = enu_to_ecef(latitude_deg, longitude_deg)
    t = np.linspace(0, 8, 201)
    # Illustrative curved path and changing attitude for the viewer.
    local = np.column_stack((18*t, 5*t, 260-3*t*t))
    state = np.zeros((len(t), 14))
    state[:, :3] = site_ecef(latitude_deg, longitude_deg, 0) + local @ R.T
    state[:, 3:6] = np.column_stack((np.full_like(t, 18),
                                     np.full_like(t, 5), -6*t)) @ R.T
    lat, lon = np.deg2rad([latitude_deg, longitude_deg])
    q0 = np.array([np.cos(lon/2)*np.cos(lat/2),
                   np.sin(lon/2)*np.sin(lat/2),
                   -np.cos(lon/2)*np.sin(lat/2),
                   np.sin(lon/2)*np.cos(lat/2)])

    def product(q1, q2):
        w, v = q1[0], q1[1:]
        s, u = q2[0], q2[1:]
        return np.r_[w*s-np.dot(v, u), w*u+s*v+np.cross(v, u)]

    for k, tk in enumerate(t):
        # Convert the original demo axes to East, North, Up for body X, Y, Z.
        roll = np.array([np.cos(0.24*tk), np.sin(0.24*tk), 0, 0])
        tilt = np.array([np.cos(0.065*tk), 0, np.sin(0.065*tk), 0])
        state[k, 6:10] = product(product(product(q0, tilt), roll), np.full(4, 0.5))
        # Body rates consistent with tilt followed by roll.
        state[k, 10:13] = [0.13*np.cos(0.48*tk),
                           -0.13*np.sin(0.48*tk), 0.48]
    state[:, 13] = 100.0 - 2.0*np.minimum(t, 5.0)
    return t, state, latitude_deg, longitude_deg


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Close-up viewer demo")
    parser.add_argument("--save", help="Save a screenshot as a PNG")
    parser.add_argument("--no-show", action="store_true", help="Do not open GUI")
    parser.add_argument("--demo", action="store_true", help="Use synthetic data")
    args = parser.parse_args()
    if args.demo:
        t, states, lat, lon = _demo()
        _render(t, states, lat, lon, show=not args.no_show,
                save_path=args.save, initial_index=len(t)//2, dry_mass_kg=50.0)
    else:
        import tomllib
        from pathlib import Path
        from main import simulate

        with Path(__file__).with_name("rocket.toml").open("rb") as file:
            config = tomllib.load(file)
        times, states = simulate(config)
        visualize_trajectory(times, states, config, show=not args.no_show,
                             save_path=args.save)

