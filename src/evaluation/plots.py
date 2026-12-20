"""Save diagnostic plots without opening an interactive window."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_flight(samples, target, title, destination):
    time = np.array([row["time_s"] for row in samples])
    position = np.array([[row[f"truth_{axis}_m"] for axis in "ned"] for row in samples])
    wind = np.array([[row["wind_n_mps"], row["wind_e_mps"]] for row in samples])
    mass = np.array([row.get("mass_kg", 1.0) for row in samples])
    variable_mass = np.ptp(mass) > 0
    fig, axes = plt.subplots(4 if variable_mass else 3, 1, figsize=(10, 10 if variable_mass else 8), sharex=True, layout="constrained")
    for index, label in enumerate(("North", "East", "Down")):
        axes[0].plot(time, position[:, index] - target[index], label=label)
    axes[0].set_ylabel("Position error (m)")
    axes[0].legend()
    axes[1].plot(time, np.linalg.norm(position - target, axis=1))
    axes[1].set_ylabel("Deviation (m)")
    axes[2].step(time, wind[:, 0], where="post", label="North")
    axes[2].step(time, wind[:, 1], where="post", label="East")
    axes[2].set_ylabel("Wind (m/s)")
    if variable_mass:
        axes[3].step(time, mass, where="post", color="#2563eb")
        axes[3].set_ylabel("Mass (kg)")
    axes[-1].set_xlabel("Simulation time (s)")
    axes[2].legend()
    for axis in axes:
        axis.grid(alpha=0.25)
    fig.suptitle(title)
    fig.savefig(destination, dpi=150)
    plt.close(fig)
