"""Ground-truth positioning and time-weighted flight metrics."""

import numpy as np

from src.environment.coordinates import position_ned


def calculate_metrics(samples, target, duration, recovery_start=None, tolerance=0.25,
                      recovery_dwell=2.0, completed=True):
    """Evaluate a complete 30-second hold or report a failed/incomplete run."""
    if len(samples) < 2:
        return {"samples": len(samples), "duration_s": 0.0, "success": False}
    time = np.array([row["time_s"] for row in samples])
    position = np.array([[row[f"truth_{axis}_m"] for axis in "ned"] for row in samples])
    velocity = np.array([[row[f"truth_v{axis}_mps"] for axis in "ned"] for row in samples])
    error = np.linalg.norm(position - target, axis=1)
    elapsed = time[-1] - time[0]
    if elapsed <= 0 or np.any(np.diff(time) <= 0):
        raise ValueError("Ground-truth timestamps must be strictly increasing")
    # Don't count duplicate packets as new measurements, or treat missing spans as stable.
    coverage = time[0] <= 0.25 and time[-1] >= duration - 0.25 and np.max(np.diff(time)) <= 0.5
    fraction = float(np.trapezoid((error <= tolerance).astype(float), time) / elapsed)
    recovery = None
    if recovery_start is not None and coverage:
        stable_since = None
        for instant, deviation in zip(time, error):
            if instant < recovery_start or deviation > tolerance:
                stable_since = None
                continue
            if stable_since is None:
                stable_since = instant
            if instant - stable_since >= recovery_dwell:
                recovery = float(stable_since - recovery_start)
                break
    return {
        "samples": len(samples),
        "duration_s": float(elapsed),
        "position_rmse_m": float(np.sqrt(np.trapezoid(error ** 2, time) / elapsed)),
        "max_deviation_m": float(error.max()),
        "velocity_rmse_mps": float(np.sqrt(np.trapezoid(np.sum(velocity ** 2, axis=1), time) / elapsed)),
        "time_within_tolerance_fraction": fraction,
        "recovery_time_s": recovery,
        "telemetry_complete": bool(coverage),
        "success": bool(completed and coverage and fraction >= 0.95),
    }
