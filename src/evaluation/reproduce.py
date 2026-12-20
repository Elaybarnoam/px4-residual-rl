"""Rebuild the README benchmark tables and reversal figure from the archived CSVs."""

import argparse
import csv
import math
from pathlib import Path
from statistics import mean

from .scenarios import ADVANCED_SCENARIOS

MODELS = {"PX4": ("",), "V2": ("",), "V3-A": ("42", "43", "44"), "V3-B": ("42", "43", "44")}


def read_snapshot(directory):
    """Require a complete matched design and check both time series against the summaries."""
    with (directory / "advanced.csv").open(newline="") as file:
        rows = list(csv.DictReader(file))
    flights = {(r["model"], r["seed"], r["scenario"]): r for r in rows}
    expected = {(model, seed, case) for model, seeds in MODELS.items()
                for seed in seeds for case in ADVANCED_SCENARIOS}
    if len(flights) != len(rows) or flights.keys() != expected:
        raise ValueError("Missing, unexpected or duplicate model/seed/scenario combination")
    for (_, _, case), row in flights.items():
        if not float(row["duration_s"]) >= ADVANCED_SCENARIOS[case].duration:
            raise ValueError(f"Incomplete simulation duration for {case}")
        for field in ("position_rmse_m", "velocity_rmse_mps", "max_deviation_m"):
            value = float(row[field])
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"Invalid {field}")
        fraction = float(row["time_within_tolerance_fraction"])
        if not 0 <= fraction <= 1 or str(fraction >= .95) != row["success"]:
            raise ValueError("Inconsistent hold metric")

    traces = {"PX4": [], "V2": []}
    with (directory / "reversal.csv").open(newline="") as file:
        for row in csv.DictReader(file):
            traces[row["model"]].append((float(row["time_s"]), float(row["position_error_m"])))
    for model, samples in traces.items():
        ref = flights[model, "", "wind_reversal"]
        if len(samples) < 2 or samples[0][0] != 0 or samples[-1][0] != float(ref["duration_s"]):
            raise ValueError(f"Incomplete reversal trace for {model}")
        integral = 0.
        for (t0, e0), (t1, e1) in zip(samples, samples[1:]):
            if not 0 < t1 - t0 <= .5 or min(e0, e1) < 0:
                raise ValueError(f"Invalid reversal sample for {model}")
            integral += (t1 - t0) * (e0**2 + e1**2) / 2
        rmse = math.sqrt(integral / samples[-1][0])
        if not math.isclose(rmse, float(ref["position_rmse_m"]), abs_tol=1e-7):
            raise ValueError(f"Reversal RMSE mismatch for {model}")
    return flights, traces


def report(flights):
    """Average scenarios equally within each seed, using unrounded SI values."""
    def score(model, seed):
        return mean(float(flights[model, seed, case]["position_rmse_m"]) for case in ADVANCED_SCENARIOS)

    lines = ["Position RMSE (cm)       PX4      V2"]
    for case in ADVANCED_SCENARIOS:
        a, b = [100 * float(flights[m, "", case]["position_rmse_m"]) for m in ("PX4", "V2")]
        lines.append(f"{case:20} {a:7.1f} {b:7.1f}")
    base, v2 = score("PX4", ""), score("V2", "")
    lines.append(f"{'Mean':20} {100*base:7.1f} {100*v2:7.1f}")
    lines.append(f"Relative reduction: {100*(1-v2/base):.1f}%")
    lines.append("\nSeed (RMSE in cm)       V3-A    V3-B    B - A")
    pairs = [(score("V3-A", s), score("V3-B", s)) for s in MODELS["V3-A"]]
    pairs.append(tuple(map(mean, zip(*pairs))))
    for label, (a, b) in zip((*MODELS["V3-A"], "Mean"), pairs):
        lines.append(f"{label:20} {100*a:7.2f} {100*b:7.2f} {100*(b-a):+8.2f}")
    return "\n".join(lines)


def plot(traces, destination):
    from matplotlib.figure import Figure
    from matplotlib.ticker import MultipleLocator

    fig = Figure(figsize=(10.5, 4.55))
    ax = fig.subplots()
    fig.subplots_adjust(left=.09, bottom=.15, right=.97, top=.77)
    fig.text(.09, .901, "Position error after a wind reversal", weight="bold", size=19, color="#182c42")
    fig.text(.09, .826, "Single SIH flight per controller   /   Wind switches from +4.5 to −4.5 m/s north at 15 s",
             size=11, color="#486078")
    ax.axvspan(5, 15, color="#ecf4fb", lw=0)
    ax.axvspan(15, 25, color="#fdf2e6", lw=0)
    for x in (5, 15, 25):
        ax.axvline(x, ls="--", color="#8494a6", lw=.9)
    for model, color, label in (("PX4", "#355387", "Stock PX4"), ("V2", "#c24c15", "PX4 + residual (V2)")):
        ax.plot(*zip(*traces[model]), color=color, lw=2.3, label=label)
    ax.axhline(.25, ls=":", color="#387563", lw=1.5)
    ax.text(.4, .34, "25 cm", color="#387563", fontsize=9)
    ax.set(xlabel="Simulation time (s)", ylabel="3D position error (m)", xlim=(0, 35), ylim=(0, 2.35))
    ax.yaxis.set_major_locator(MultipleLocator(.5))
    ax.grid(axis="y", color="#d4dfe7", lw=.6)
    ax.spines[:].set_visible(False)
    ax.legend(loc="upper right", frameon=False, fontsize=10)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, dpi=180)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("docs/data"))
    parser.add_argument("--figure", type=Path, help="Optional output PNG (requires Matplotlib)")
    args = parser.parse_args()
    snapshot, traces = read_snapshot(args.data)
    print(report(snapshot))
    if args.figure:
        plot(traces, args.figure)
