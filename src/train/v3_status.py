"""Read completed paired batches without opening the simulator."""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from src.controllers import PX4Residual
from src.models import GRUActorCritic


def bias(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = GRUActorCritic(checkpoint["observation_dim"], checkpoint["action_dim"],
                           checkpoint["hidden_dim"], checkpoint["structured_feedback"],
                           checkpoint["horizontal_symmetry"])
    model.load_state_dict(checkpoint["model_state_dict"])
    controller = PX4Residual(model.eval(), checkpoint["max_acceleration"])
    x = np.zeros(9, dtype=np.float32)
    for _ in range(60):
        x[6:] = controller.predict(x)
    return np.linalg.norm(x[6:8])


def rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def report(root):
    for seed in sorted(root.glob("seed_*")):
        batches = [{p.parent.name: p.parent for p in (seed / v).glob("*/latest.pt")
                    if p.parent.name.isdigit()} for v in ("A", "B")]
        paired = sorted(batches[0].keys() & batches[1].keys())
        print(seed.name, "completed flights A/B", *(max(b, default="0") for b in batches))
        if not paired:
            continue
        for key in paired:
            a, b = [rows(batch[key] / "training.csv") for batch in batches]
            if [r["wind_schedule"] for r in a] != [r["wind_schedule"] for r in b]:
                raise ValueError(f"Schedule mismatch in {seed.name} batch {key}")
        print(f"Matched through {paired[-1]} flights")
        for variant, batch in zip(("A", "B"), batches):
            folder = batch[paired[-1]]
            print(f"{variant} synthetic horizontal bias after 60 steps = {bias(folder / 'latest.pt'):.5f} m/s²")
            for summary in sorted(folder.glob("evaluation/*/summary.csv")):
                flights = rows(summary)
                if len(flights) == 4 and all(r["status"] == "completed" for r in flights):
                    mean = np.mean([float(r["position_rmse_m"]) for r in flights])
                    print(f"{variant} advanced mean position RMSE = {mean*100:.2f} cm")
                else:
                    print(f"Partial evaluation in {summary}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("checkpoints/v3"))
    torch.set_num_threads(1)
    report(parser.parse_args().root)
