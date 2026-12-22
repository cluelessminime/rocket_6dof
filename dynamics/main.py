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

    return times, states


def main():
    with Path(__file__).with_name("rocket.toml").open("rb") as file:
        config = tomllib.load(file)

    times, states = simulate(config)
    lat, lon, alt = ecef_to_geographic(states[-1, :3])
    print(f"Completed {len(times)-1} steps at t={times[-1]:.6g} s")
    print(f"Final position: {lat:.7f}°, {lon:.7f}°, ellipsoidal height {alt:.2f} m")
    return times, states


if __name__ == "__main__":
    main()

