"""Run repeatable PX4 SIH hover benchmarks and save flight data."""

import argparse
import csv
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from src.controllers import PX4Baseline, PX4Residual
from src.models import GRUActorCritic
import torch
from src.environment import Environment

from .metrics import calculate_metrics, position_ned
from .plots import plot_flight
from .scenarios import ADVANCED_SCENARIOS, SCENARIOS


SUMMARY_FIELDS = (
    "scenario", "repeat", "startup_attempts", "status", "error", "samples", "duration_s", "position_rmse_m",
    "max_deviation_m", "velocity_rmse_mps", "time_within_tolerance_fraction",
    "recovery_time_s", "telemetry_complete", "success",
)


def run_flight(env, controller, scenario):
    samples = []
    target = None
    origin = None
    recovery_start = None
    completed = False
    error = ""
    attempt = 0
    try:
        controller.reset()
        # Only retry preflight timeouts. Never discard an in-flight failure.
        for attempt in range(1, 4):
            try:
                observation, info = env.reset()
                break
            except TimeoutError as exc:
                if attempt == 3:
                    raise
                env.close()
                print(f"PX4 startup timeout ({attempt}/3): {exc}. Retrying.", flush=True)
        origin = info["ground_truth_origin"]
        target = np.asarray(info["target_offset_ned"])
        truth = info["ground_truth"]
        if origin is None or truth is None:
            raise RuntimeError("SIH ground-truth telemetry is required for baseline evaluation")
        start_time = truth["time_usec"]
        # SIH time determines completion. Wall time only bounds stalled runs.
        last_progress = time.monotonic()
        deadline = last_progress + 3 * scenario.duration + 10
        truncated = False
        last_time = None
        wind = (0.0, 0.0)
        next_event = 0
        next_mass_event = 0
        mass_kg = 1.0
        while True:
            truth = info["ground_truth"]
            if truth is None:
                raise RuntimeError("Ground-truth telemetry was lost during the flight")
            elapsed = (truth["time_usec"] - start_time) / 1e6
            if last_time is not None and elapsed < last_time:
                raise RuntimeError("SIH simulation clock moved backwards")

            now = time.monotonic()
            if elapsed != last_time:
                last_progress = now
            elif now - last_progress >= 5:
                raise TimeoutError("SIH clock stalled for 5 seconds")
            if now >= deadline and elapsed < scenario.duration:
                raise TimeoutError("SIH exceeded evaluation wall-time budget")

            while next_event < len(scenario.wind_events) and elapsed >= scenario.wind_events[next_event][0]:
                scheduled, north, east = scenario.wind_events[next_event]
                if wind != (north, east):
                    env.set_wind(north, east)
                    wind = (north, east)
                if scheduled == scenario.recovery_start:
                    recovery_start = elapsed
                next_event += 1

            while next_mass_event < len(scenario.mass_events) and elapsed >= scenario.mass_events[next_mass_event][0]:
                scheduled, mass_kg = scenario.mass_events[next_mass_event]
                env.set_mass(mass_kg)
                if scheduled == scenario.recovery_start:
                    recovery_start = elapsed
                next_mass_event += 1

            if elapsed != last_time:
                position = position_ned(truth, origin)
                estimate = info["position_ned"]
                row = {"time_s": elapsed, "wind_n_mps": wind[0], "wind_e_mps": wind[1], "mass_kg": mass_kg,
                       "truth_time_usec": truth["time_usec"], "truth_latitude_deg": truth["latitude_deg"],
                       "truth_longitude_deg": truth["longitude_deg"], "truth_altitude_m": truth["altitude_m"]}
                for index, axis in enumerate("ned"):
                    row[f"truth_{axis}_m"] = float(position[index])
                    row[f"truth_v{axis}_mps"] = float(truth["velocity_ned"][index])
                    row[f"target_{axis}_m"] = float(target[index])
                    row[f"estimated_{axis}_m"] = float(estimate[index])
                    row[f"estimated_target_{axis}_m"] = float(info["target_ned"][index])
                samples.append(row)
                last_time = elapsed

            if elapsed >= scenario.duration:
                completed = True
                break
            if truncated:
                error = "Episode step limit reached before the requested simulation duration"
                break
            observation, _, terminated, truncated, info = env.step(controller.predict(observation))
            if terminated:
                error = "PX4 left armed offboard mode"
                break
    except (RuntimeError, TimeoutError, OSError, ValueError) as exc:
        error = str(exc)
    finally:
        env.close()

    metrics = calculate_metrics(samples, target, scenario.duration, recovery_start, completed=completed)
    status = "completed" if completed and metrics.get("telemetry_complete") else "failed"
    if status == "failed" and not error:
        error = "Incomplete ground-truth sample coverage"
    return samples, target, {"startup_attempts": attempt, "status": status, "error": error, **metrics}


def write_csv(path, rows, fields):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def summarize_scenarios(summaries):
    rows = []
    for scenario in dict.fromkeys(row["scenario"] for row in summaries):
        runs = [row for row in summaries if row["scenario"] == scenario]
        completed = [row for row in runs if row["status"] == "completed"]
        rows.append({
            "scenario": scenario,
            "runs": len(runs),
            "completed_runs": len(completed),
            "hold_success_rate": sum(row["success"] for row in runs) / len(runs),
            "mean_position_rmse_m": float(np.mean([row["position_rmse_m"] for row in completed])) if completed else None,
        })
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", choices=["all", "advanced", *SCENARIOS, *ADVANCED_SCENARIOS], default="all")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--px4-path", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    px4_path = args.px4_path or Path(__file__).resolve().parents[2] / "third_party/PX4-Autopilot"
    if not (px4_path / "Makefile").is_file():
        parser.error(f"PX4 checkout not found at {px4_path}. See src/environment/README.md")

    if args.scenario == "all":
        scenarios = list(SCENARIOS.values())
    elif args.scenario == "advanced":
        scenarios = list(ADVANCED_SCENARIOS.values())
    else:
        scenarios = [(SCENARIOS | ADVANCED_SCENARIOS)[args.scenario]]
    controller = PX4Baseline()
    max_acceleration = 1.0
    acceleration_observation = False
    if args.checkpoint:
        checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        model = GRUActorCritic(checkpoint["observation_dim"], checkpoint["action_dim"], checkpoint["hidden_dim"], checkpoint.get("structured_feedback", False),
                               horizontal_symmetry=checkpoint.get("horizontal_symmetry", False))
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()
        max_acceleration = checkpoint["max_acceleration"]
        acceleration_observation = checkpoint["observation_dim"] == 15
        controller = PX4Residual(model, max_acceleration)
    output_root = args.output or Path("results/px4_residual" if args.checkpoint else "results/px4_baseline")
    output = output_root / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    logs = output / "flight_logs"
    plots = output / "plots"
    logs.mkdir(parents=True)
    plots.mkdir()
    summaries = []
    for scenario in scenarios:
        for repeat in range(1, args.repeats + 1):
            name = f"{scenario.name}_{repeat:02d}"
            print(f"Running {name}", flush=True)
            env = Environment(px4_path=px4_path, episode_seconds=None, max_acceleration=max_acceleration,
                              acceleration_observation=acceleration_observation)
            samples, target, summary = run_flight(env, controller, scenario)
            summaries.append({"scenario": scenario.name, "repeat": repeat, **summary})
            if samples:
                write_csv(logs / f"{name}.csv", samples, list(samples[0]))
                plot_flight(samples, target, name, plots / f"{name}.png")
            write_csv(output / "summary.csv", summaries, SUMMARY_FIELDS)
            aggregate = summarize_scenarios(summaries)
            write_csv(output / "scenario_summary.csv", aggregate, list(aggregate[0]))
            print(f"{name}: {summary['status']}, position RMSE = {summary.get('position_rmse_m', 'unavailable')}", flush=True)
            if summary["error"]:
                print(summary["error"], flush=True)
    print(f"Results: {output}")
    return int(any(row["status"] == "failed" for row in summaries))


if __name__ == "__main__":
    raise SystemExit(main())
