import numpy as np

# C'_L = C_L_alpha(Mach) * alpha
# C'_D = C_D_alpha=0(Mach) * k_1 * alpha^k_2
# d'_CoP = alpha(Mach) * alpha ^ b(Mach)

# sigma_a = np.exp(-((Mach - 1) / deviation)**2)

# f_g --> random number generator of gaussian
# C_L = C'_L + C_L_fr * f_g(sigma_a)
# C_D = C'_D + C_D_fr * f_g(sigma_a)
# d_CoP = d'_CoP + C_CoP_fr * f_g(sigma_a)

def lift_coefficient(
        Mach,
        alpha,
        generic_coefficient, # make zero to turn off fluctuations
        delta
) -> float:

    C_lift = lift_interpolator(Mach) * alpha + generic_coefficient * f_g(mach_std_deviation(Mach, delta))

    return 0.1

def drag_coefficient(
        Mach,
        alpha,
        k1,
        k2,
        generic_coefficient, # make zero to turn off fluctuations
        delta
) -> float:

    C_drag = drag_interpolator(Mach) + k1 * alpha**k2 + generic_coefficient * f_g(mach_std_deviation(Mach, delta))  

    return 0.1

def cop_position(
        Mach,
        alpha,
        generic_coefficient, # make zero to turn off fluctuations
        delta
) -> float:

    cop_pos = a_interpolator(Mach) * alpha**(b_interpolator(Mach)) + generic_coefficient * f_g(mach_std_deviation(Mach, delta))

    return 0.1



def lift_interpolator(Mach) -> float:
    # Interpolating function from set of data

    return 1

def drag_interpolator(Mach) -> float:
    # Interpolating function from set of data at alpha = 0

    return 1

def a_interpolator(Mach) -> float:
    # Interpolating function froms set of data with CoP modelled as a power function

    return 1

def b_interpolator(Mach) -> float:
    # Interpolating function froms set of data with CoP modelled as a power function

    return 1



def mach_std_deviation(Mach, delta) -> float:
    # Decides how close you need to be to Mach = 1 to feel fluctuations at maximum magnituded

    sigma_a = np.exp(-((Mach - 1) / delta)**2)
    
    return sigma_a

def f_g(sigma_a, seed) -> float:
    # Generates a random magnitude for the fluctuations based on the deviations provided by Mach

    rng = np.random.default_rng(seed)

    return rng.normal(loc=0, scale=sigma_a)