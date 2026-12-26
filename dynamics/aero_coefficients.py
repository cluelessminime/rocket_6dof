import math
import warnings

import numpy as np
from scipy.interpolate import CubicSpline

# Approximate readings from Fig. 3. Replace these rows with calibrated
# data if available. Columns: Mach, CL_alpha [1/rad], CD0, a, b.
_TABLE = np.array([
    [0.0, 1.14, .080, 8.10, -.630],
    [0.3, 1.14, .073, 7.90, -.630],
    [0.5, 1.14, .070, 7.10, -.640],
    [0.6, 1.17, .073, 5.20, -.660],
    [0.7, 1.35, .092, 2.85, -.705],
    [0.8, 1.63, .120, 1.20, -.770],
    [0.9, 1.90, .175, 0.92, -.795],
    [1.0, 1.97, .290, 1.20, -.780],
    [1.1, 1.68, .343, 1.45, -.760],
    [1.2, 1.56, .358, 1.66, -.748],
    [1.4, 1.43, .345, 1.89, -.736],
    [1.6, 1.36, .312, 1.99, -.732],
    [2.0, 1.27, .262, 2.05, -.730],
    [2.5, 1.20, .225, 1.99, -.733],
    [3.0, 1.14, .202, 1.86, -.740],
    [4.0, 1.05, .170, 1.58, -.752],
    [5.0, .98,  .145, 1.37, -.763],
    [6.0, .91,  .124, 1.23, -.771],
    [7.0, .86,  .108, 1.16, -.776],
    [8.0, .81,  .095, 1.10, -.780],
    [9.0, .77,  .086, 1.06, -.783],
    [10., .73,  .080, 1.03, -.785],
])
_SPLINE = CubicSpline(_TABLE[:, 0], _TABLE[:, 1:], extrapolate=False)

_REFERENCE_LENGTH = 41.0  # m FROM THE STUDY THE TABULATED DATA CAME FROM

def make_aero_sampler(config):
    aero = config["aerodynamics"]
    if not aero.get("enable_fluctuations", False):
        return lambda: config
    if aero["model"] != "tabulated":
        raise ValueError("Fluctuations require the tabulated model")
    rng = np.random.default_rng(config["simulation"]["seed"])

    def sample():
        return dict(config, _aero_noise=rng.standard_normal(3)) # gaussian sample in three dimensions

    return sample


def get_aero_coefficients(Mach, alpha, config) -> tuple[float, float, float]:
    aero = config["aerodynamics"]
    model = aero["model"]
    if model == "fixed":
        fixed = aero["fixed"]
        return fixed["C_L"], fixed["C_D"], fixed["d_CoP"]
    if model == "semiempirical":
        raise NotImplementedError("Semi-empirical aerodynamics")
    if model != "tabulated":
        raise ValueError(f"Unknown aerodynamic model: {model}")

    if not math.isfinite(Mach) or Mach < 0 or not 0 <= alpha <= math.pi:
        raise ValueError("Expected finite Mach >= 0 and alpha in [0, pi] rad")
    if Mach > _TABLE[-1, 0]:
        warnings.warn("Mach above table range. Holding Mach 10 values.")
    if alpha > math.radians(10):
        warnings.warn("Incidence exceeds Fig. 3's plotted range. Fit may be unreliable.")

    params = aero.get("tabulated", {})
    floor = math.radians(params.get("alpha_floor_deg", 1.0)) # singularity at alpha = 0
    scale = config["geometry"]["L_ref"] / _REFERENCE_LENGTH
    k1, k2 = params.get("k1", 1.4), params.get("k2", 2.0)
    if not (0 < floor <= math.pi and scale > 0 and k1 >= 0 and k2 > 0):
        raise ValueError("Invalid tabulated aerodynamic parameters")

    slope, cd0, a, b = _SPLINE(min(Mach, _TABLE[-1, 0]))
    cl = slope * alpha
    cd = cd0 + k1 * alpha**k2
    cop = scale * a * max(alpha, floor)**b
    nominal = np.array([cl, cd, cop])

    if aero.get("enable_fluctuations", False):
        if "_aero_noise" not in config:
            raise ValueError("Pass a config from make_aero_sampler once per solver step")
        delta = params.get("delta", 0.2)
        fractions = np.asarray(params.get("fractions", [0.02]*3), dtype=float)
        if not (math.isfinite(delta) and delta > 0):
            raise ValueError("delta must be finite and positive")
        if fractions.shape != (3,) or not np.isfinite(fractions).all() or (fractions < 0).any():
            raise ValueError("Expected three nonnegative finite fluctuation fractions")
        sigma = math.exp(-((Mach - 1.0) / delta)**2)
        nominal *= 1.0 + fractions * sigma * config["_aero_noise"]

    if not np.isfinite(nominal).all() or nominal[1] < 0:
        raise ValueError("Nonfinite aerodynamic result or negative drag")
    return tuple(map(float, nominal))
