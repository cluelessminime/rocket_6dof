import numpy as np

# C'_L = C_L_alpha(Mach) * alpha
# C'_D = C_D_alpha=0(Mach) * k_1 * alpha^k_2
# d'_CoP = alpha(Mach) * alpha ^ b(Mach)

# sigma_a = np.exp(-((Mach - 1) / deviation)**2)

# f_g --> random number generator of gaussian
# C_L = C'_L + C_L_fr * f_g(sigma_a)
# C_D = C'_D + C_D_fr * f_g(sigma_a)
# d_CoP = d'_CoP + C_CoP_fr * f_g(sigma_a)

def get_aero_coefficients(
        Mach,
        alpha,
        config
) -> tuple[float, float, float]:

    aero = config["aerodynamics"]
    model = aero["model"]

    if model == "fixed":

        C_L = aero["fixed"]["C_L"]
        C_D = aero["fixed"]["C_D"]
        d_CoP = aero["fixed"]["d_CoP"]

    elif model == "tabulated":

        raise NotImplementedError("Tabulated aerodynamics")

    elif model == "semiempirical":

        raise NotImplementedError("Semi-empirical aerodynamics")

    else:

        raise ValueError(f"Unknown aerodynamic model: {model}")

    return C_L, C_D, d_CoP