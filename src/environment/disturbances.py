"""Sample different wind conditions for each training episode."""

import numpy as np


def sample_wind_schedule(rng: np.random.Generator, duration: float, max_wind: float):
    """Return a wind profile and (time, north, east) event tuples in SI units."""
    def vector(time):
        speed = rng.uniform(0.5 * max_wind, max_wind)
        direction = rng.uniform(-np.pi, np.pi)
        return (time, float(speed * np.cos(direction)), float(speed * np.sin(direction)))

    zero = (0.0, 0.0, 0.0)
    profile = rng.choice(("calm", "constant", "gust", "changing"), p=(0.2, 0.3, 0.25, 0.25))
    if max_wind == 0 or profile == "calm":
        return "calm", (zero,)
    if profile == "constant":
        return profile, (vector(0.0),)
    if profile == "gust":
        start = duration * rng.uniform(0.2, 0.45)
        end = start + duration * rng.uniform(0.1, 0.25)
        return profile, (zero, vector(start), (end, 0.0, 0.0))
    return profile, (zero, vector(duration / 3), vector(2 * duration / 3))


def sample_curriculum_schedule(rng: np.random.Generator, duration: float, max_wind: float, progress: float):
    """Mix progressively harder randomized conditions, independently of the fixed benchmarks."""
    stage = 0 if progress < 1 / 3 else 1 if progress < 2 / 3 else 2
    wind_limit = min(max_wind, (2.5, 3.5, max_wind)[stage])
    if stage == 0 or wind_limit == 0 or rng.random() < 0.45:
        profile, wind = sample_wind_schedule(rng, duration, wind_limit)
    else:
        profile = str(rng.choice(("reversal", "bursts", "variable")))
        start = float(duration * rng.uniform(0.12, 0.25))
        finish = float(duration * rng.uniform(0.70, 0.88))
        direction = rng.uniform(-np.pi, np.pi)
        magnitude = rng.uniform(0.55 * wind_limit, wind_limit)
        north, east = float(magnitude * np.cos(direction)), float(magnitude * np.sin(direction))
        if profile == "reversal":
            midpoint = (start + finish) / 2
            wind = ((0.0, 0.0, 0.0), (start, north, east), (midpoint, -north, -east), (finish, 0.0, 0.0))
        else:
            count = int(rng.integers(3, 7))
            times = np.linspace(start, finish, count + 1)[:-1]
            events = [(0.0, 0.0, 0.0)]
            for index, instant in enumerate(times):
                speed = rng.uniform(0.25 * wind_limit, wind_limit)
                angle = direction + rng.uniform(-np.pi, np.pi)
                if profile == "bursts" and index % 2:
                    speed = 0.0
                events.append((float(instant), float(speed * np.cos(angle)), float(speed * np.sin(angle))))
            wind = (*events, (finish, 0.0, 0.0))
    # The exact held-out mass change is 20%; training uses smaller random changes.
    mass = ()
    if stage == 2 and rng.random() < 0.3:
        mass = ((float(duration * rng.uniform(0.1, 0.3)), float(rng.uniform(0.95, 1.15))),
                (float(duration * rng.uniform(0.7, 0.85)), 1.0))
    return profile, wind, mass, stage


def balanced_schedule(seed, index, duration, max_wind):
    """Mirror every flight. Each eight-flight block includes a strong reversal."""
    block, slot = divmod(index, 8)
    rng = np.random.default_rng([seed, index // 2])
    profile = ("reversal", "bursts", "constant", ("calm", "gust", "variable")[block % 3])[slot // 2]
    stage = min(2, block // 10)
    limit = min(max_wind, (3.5, 4.5, 6.0)[stage])
    speed = limit * rng.uniform(0.8 if profile == "reversal" else 0.5, 1)
    angle = rng.uniform(-np.pi, np.pi)
    sign = 1 if index % 2 == 0 else -1

    def event(t, factor=1., turn=0.):
        v = sign * speed * factor
        return (float(t * duration), float(v * np.cos(angle + turn)), float(v * np.sin(angle + turn)))

    start, mid, stop = rng.uniform(.12, .2), rng.uniform(.4, .52), rng.uniform(.72, .82)
    wind = [event(0, 0)]
    if profile == "reversal":
        wind += [event(start), event(mid, -1), event(stop, 0)]
    elif profile == "constant":
        wind = [event(0)]
    elif profile == "gust":
        wind += [event(start), event(start + .15, 0)]
    elif profile in ("bursts", "variable"):
        for i, t in enumerate(np.linspace(start, stop, 6, endpoint=False)):
            factor = 0 if profile == "bursts" and i % 2 else rng.uniform(.5, 1)
            wind.append(event(t, factor, rng.uniform(-np.pi, np.pi)))
        wind.append(event(stop, 0))
    mass = ()
    if slot // 2 == 2 and block % 2:
        mass = ((duration * .22, float(rng.uniform(.95, 1.15))), (duration * .8, 1.))
    return profile, tuple(wind), mass, stage
