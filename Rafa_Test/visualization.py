"""Close-up interactive 3D viewer for Rafa-Sim.

Expected simulation state history:
    states[:, 0:3]    position in ECEF [m]
    states[:, 3:6]    ECEF-relative velocity expressed in ECEF [m/s]
    states[:, 6:10]   scalar-first Body -> ECEF quaternion [w, x, y, z]
    states[:, 10:13]  Body-relative-to-ECEF angular rates in Body [rad/s]

Example:
    from visualization import visualize_trajectory
    visualize_trajectory(time, solution,
                         latitude_deg=cfg.site_latitude,
                         longitude_deg=cfg.site_longitude,
                         ground_height_m=cfg.site_ground_height_m,
                         wind_ecef=cfg.wind_ecef,
                         rocket_length_m=5.0)

Only numpy and matplotlib are required. The model is a schematic drawing;
rocket_length_m changes only its visual size, not the simulated dynamics.
Run this module directly to display an illustrative demo.
"""

import argparse

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, ScalarFormatter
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


def _enu_to_ecef(latitude_deg, longitude_deg):
    lat, lon = np.deg2rad([latitude_deg, longitude_deg])
    s, c = np.sin(lat), np.cos(lat)
    sl, cl = np.sin(lon), np.cos(lon)
    return np.array([[-sl, -s*cl, c*cl],
                     [ cl, -s*sl, c*sl],
                     [0.0,     c,    s]])


def _site_ecef(latitude_deg, longitude_deg, height_m):
    lat, lon = np.deg2rad([latitude_deg, longitude_deg])
    c, s = np.cos(lat), np.sin(lat)
    N = WGS84_A / np.sqrt(1.0 - WGS84_E2*s*s)
    return np.array([(N + height_m)*c*np.cos(lon),
                     (N + height_m)*c*np.sin(lon),
                     (N*(1.0-WGS84_E2) + height_m)*s])


def _body_to_ecef(q):
    q = np.asarray(q, dtype=float)
    n = np.linalg.norm(q)
    if n == 0 or not np.isfinite(n):
        raise ValueError("Invalid quaternion in simulation history.")
    w, x, y, z = q/n
    return np.array([
        [1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y)],
        [2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x)],
        [2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)]])


def _line3(artist, xyz):
    artist.set_data_3d(xyz[:, 0], xyz[:, 1], xyz[:, 2])


def _rocket_mesh():
    """Schematic mesh, normalized to unit total length. Nose is body +X."""
    n = 32
    angles = np.linspace(0, 2*np.pi, n, endpoint=False)
    # The long axis is X. A painted band and stripe make roll visible.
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
    return faces, colors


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


def visualize_trajectory(time, states, latitude_deg, longitude_deg,
                         ground_height_m=0.0, show=True, save_path=None,
                         initial_index=0, wind_ecef=None,
                         rocket_length_m=5.0, view_width_lengths=1.9,
                         follow_vehicle=True):
    """Render one ENU flight scene; return (figure, time-slider).

    The default follow camera moves with the rocket. Zoom changes the camera
    width in displayed rocket lengths. Overview fits the entire flight and
    site. The ENU arrows at the vehicle are a translated reference triad:
    they have the same fixed orientation as the ENU axes at the site.

    Positions and path are in metres, but the rocket model is illustrative.
    Wind is a prescribed ECEF-relative vector (an arrow shows its direction,
    not an equivalent position or a physically scaled length).
    """
    t = np.asarray(time, dtype=float)
    y = np.asarray(states, dtype=float)
    if t.ndim != 1 or y.shape != (len(t), 13) or len(t) == 0:
        raise ValueError("Expected time (N,) and states (N,13), with N >= 1.")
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

    L = float(rocket_length_m)
    R_enu_e = _enu_to_ecef(latitude_deg, longitude_deg)
    site_e = _site_ecef(latitude_deg, longitude_deg, ground_height_m)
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

    fig = plt.figure(figsize=(12, 8.6), facecolor=BG)
    fig.text(0.055, 0.94, "RAFA-SIM", color=WHITE, fontsize=22,
             fontweight="bold")
    fig.text(0.055, 0.90, "3D flight viewer  /  Local ENU frame  /  Drag to orbit",
             color=MUTED, fontsize=11)
    mode_text = fig.text(0.72, 0.94, "", color=TRAJECTORY, fontsize=11,
                         fontweight="bold", ha="right")

    ax = fig.add_axes([0.035, 0.205, 0.70, 0.665], projection="3d")
    _style_scene(ax)

    # Live 3D scene: all elements use the same local coordinates.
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

    # Telemetry and reference legend on one compact side panel.
    panel = fig.add_axes([0.745, 0.22, 0.225, 0.64], facecolor=PANEL)
    panel.set_xticks([]); panel.set_yticks([])
    for spine in panel.spines.values():
        spine.set_visible(False)
    panel.text(0.08, 0.94, "FLIGHT STATE", color=MUTED, fontsize=9,
               weight="bold", transform=panel.transAxes)
    clock = panel.text(0.08, 0.875, "", color=WHITE, fontsize=25,
                       weight="bold", transform=panel.transAxes)
    telemetry = panel.text(0.08, 0.79, "", color=WHITE, fontsize=10,
                           family="monospace", va="top",
                           linespacing=1.6, transform=panel.transAxes)
    panel.plot([0.08, 0.92], [0.40, 0.40], color="#34505e",
               transform=panel.transAxes, linewidth=0.8)
    panel.text(0.08, 0.35, "REFERENCE FRAMES", color=MUTED, fontsize=9,
               weight="bold", transform=panel.transAxes)
    panel.text(0.08, 0.29, "Fixed ENU directions", color=WHITE, fontsize=9,
               transform=panel.transAxes)
    panel.text(0.08, 0.19, "Rotating body directions", color=WHITE, fontsize=9,
               transform=panel.transAxes)
    for i, (name, c) in enumerate(zip(("E", "N", "U"), ENU_COLORS)):
        x = 0.08+i*0.28
        panel.plot([x, x+0.09], [0.245, 0.245], color=c, linestyle="--",
                   lw=2, transform=panel.transAxes)
        panel.text(x+0.12, 0.235, name, color=c, fontsize=10,
                   transform=panel.transAxes, weight="bold")
    for i, (name, c) in enumerate(zip(("+X", "+Y", "+Z"), BODY_COLORS)):
        x = 0.08+i*0.28
        panel.plot([x, x+0.09], [0.145, 0.145], color=c,
                   lw=2, transform=panel.transAxes)
        panel.text(x+0.10, 0.135, name, color=c, fontsize=9,
                   transform=panel.transAxes, weight="bold")
    panel.text(0.08, 0.075, "Track", color=TRAJECTORY, fontsize=9,
               transform=panel.transAxes, weight="bold")
    if wind_ecef is not None:
        panel.text(0.46, 0.075, "Wind  →", color=WHITE, fontsize=9,
                   transform=panel.transAxes)

    fig.text(0.055, 0.025,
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
        R_b_enu = R_enu_e.T @ _body_to_ecef(y[k, 6:10])
        width = float(zoom.val)*L if follow[0] else overview_span
        centre = p if follow[0] else overview_centre
        low, high = centre-width/2, centre+width/2
        ax.set(xlim=(low[0], high[0]), ylim=(low[1], high[1]),
               zlim=(low[2], high[2]))

        # Clip both past and future paths to the active camera cube.
        _line3(trail, _clip_track(positions[:k+1], low, high))
        _line3(future, _clip_track(positions[k:], low, high))
        mesh.set_verts([p + L*(face @ R_b_enu.T) for face in faces])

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
        # Tilt is the angle between body +X and local Up.
        tilt = np.degrees(np.arccos(np.clip(R_b_enu[2, 0], -1, 1)))
        clock.set_text(f"{t[k]:.2f} s")
        telemetry.set_text(
            f"E {p[0]:10.2f} m\nN {p[1]:10.2f} m\nU {p[2]:10.2f} m\n"
            f"|v| {np.linalg.norm(v):8.2f} m/s\n"
            f"Tilt {tilt:7.1f}°\n"
            f"p {omega[0]:+9.3f} rad/s\nq {omega[1]:+9.3f} rad/s\n"
            f"r {omega[2]:+9.3f} rad/s"
            + (f"\nWind {wind_speed:6.2f} m/s" if wind_ecef is not None else ""))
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
    fig._rafa_widgets = (slider, zoom, play, mode, timer)
    update(k0)

    if save_path is not None:
        fig.savefig(save_path, dpi=150, facecolor=BG)
    if show:
        plt.show()
    return fig, slider


def _demo():
    """Synthetic plotting fixture; not a physical or optimized trajectory."""
    latitude_deg, longitude_deg = 38.448, -122.4194
    R = _enu_to_ecef(latitude_deg, longitude_deg)
    t = np.linspace(0, 5, 151)
    # Illustrative curved path and changing attitude for the viewer.
    local = np.column_stack((18*t, 5*t, 200-4*t*t))
    state = np.zeros((len(t), 13))
    state[:, :3] = _site_ecef(latitude_deg, longitude_deg, 0) + local @ R.T
    state[:, 3:6] = np.column_stack((np.full_like(t, 18),
                                     np.full_like(t, 5), -8*t)) @ R.T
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
        # Starting +X Up, +Y East, +Z North. Add roll and tilt for the demo.
        roll = np.array([np.cos(0.24*tk), np.sin(0.24*tk), 0, 0])
        tilt = np.array([np.cos(0.065*tk), 0, np.sin(0.065*tk), 0])
        state[k, 6:10] = product(product(q0, tilt), roll)
        # Body rates consistent with tilt followed by roll.
        state[k, 10:13] = [0.48, 0.13*np.cos(0.48*tk),
                          -0.13*np.sin(0.48*tk)]
    return t, state, latitude_deg, longitude_deg


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Rafa-Sim close-up viewer demo")
    parser.add_argument("--save", help="Save a screenshot as a PNG")
    parser.add_argument("--no-show", action="store_true", help="Do not open GUI")
    args = parser.parse_args()
    t, states, lat, lon = _demo()
    visualize_trajectory(t, states, lat, lon, show=not args.no_show,
                         save_path=args.save, initial_index=len(t)//2,
                         wind_ecef=10*_enu_to_ecef(lat, lon)[:, 0])
