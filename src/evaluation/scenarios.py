"""Fixed disturbance schedules, expressed in simulation seconds and m/s NED."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Scenario:
    name: str
    wind_events: tuple[tuple[float, float, float], ...]
    duration: float = 30.0
    recovery_start: float | None = None
    mass_events: tuple[tuple[float, float], ...] = ()


SCENARIOS = {
    "hover": Scenario("hover", ((0, 0, 0),)),
    "wind_1ms": Scenario("wind_1ms", ((0, 1, 0),)),
    "wind_3ms": Scenario("wind_3ms", ((0, 3, 0),)),
    "gust": Scenario("gust", ((0, 0, 0), (10, 3, 0), (12, 0, 0)), recovery_start=12),
    "changing_wind": Scenario("changing_wind", ((0, 0, 0), (10, 3, 0), (20, 0, 3))),
}

# Held-out stress tests. Wind values are fixed NED velocity components, with
# vector magnitudes above the 3 m/s limit used in training where specified.
ADVANCED_SCENARIOS = {
    "diagonal_wind": Scenario("diagonal_wind", ((0, 0, 0), (5, 3.2, 3.2), (25, 0, 0)),
                              duration=35, recovery_start=25),
    "wind_reversal": Scenario("wind_reversal", ((0, 0, 0), (5, 4.5, 0), (15, -4.5, 0), (25, 0, 0)),
                              duration=35, recovery_start=25),
    "rapid_gusts": Scenario("rapid_gusts", ((0, 0, 0), (5, 3, 1), (7, -2, 3), (9, 0, 0),
                                           (11, 4, -1), (13, -3, -2), (15, 0, 0),
                                           (17, 1, 4), (19, -4, 0), (21, 0, -3), (24, 0, 0)),
                            duration=35, recovery_start=24),
    "mass_and_wind": Scenario("mass_and_wind", ((0, 0, 0), (10, 2.5, 2.5), (25, 0, 0)),
                              duration=40, recovery_start=25, mass_events=((5, 1.2), (25, 1.0))),
}
