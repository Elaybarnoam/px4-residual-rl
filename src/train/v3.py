"""Alternate matched V3-A/B batches on the single local PX4 SIH instance."""
import argparse
import subprocess
import sys
from time import time_ns
from dataclasses import replace
from pathlib import Path

from .config import TrainingConfig
from .main import train


def run(root, episodes, seeds):
    initial = Path("checkpoints/residual_round4_batched/latest.pt")
    defaults = TrainingConfig()
    incomplete = []
    for seed in seeds:
        for offset in range(0, episodes, 8):
            count = min(8, episodes - offset)
            for variant in ("A", "B"):
                folder = root / f"seed_{seed}" / variant
                previous = initial if offset == 0 else folder / f"{offset:04d}/latest.pt"
                output = folder / f"{offset + count:04d}"
                if (output / "latest.pt").exists():
                    continue
                if output.exists():
                    output.rename(folder / f"{output.name}.partial-{time_ns()}")
                config = replace(defaults, seed=seed, episodes=count, episodes_per_update=8,
                                 episode_seconds=20., speed_factor=4., max_wind=6.,
                                 balanced_offset=offset, structured_feedback=True,
                                 horizontal_symmetry=variant == "B", reward_scale=.05,
                                 reward=replace(defaults.reward, deviation=4.), update_epochs=8)
                print(f"Seed {seed} V3-{variant} flights {offset + 1}-{offset + count}", flush=True)
                train(config, output, resume=previous, reset_optimizer=offset == 0)
            if offset + count == episodes:
                for variant in ("A", "B"):
                    folder = root / f"seed_{seed}" / variant / f"{episodes:04d}"
                    if (folder / "evaluated").exists():
                        continue
                    result = subprocess.run([sys.executable, "-m", f"{__package__.split('.')[0]}.evaluation.main",
                                             "--scenario", "advanced", "--checkpoint", str(folder / "latest.pt"),
                                             "--output", str(folder / "evaluation")])
                    if result.returncode == 0:
                        (folder / "evaluated").touch()
                    else:
                        incomplete.append(str(folder))
                        print(f"Incomplete evaluation at {folder}", flush=True)
    if incomplete:
        raise SystemExit("Incomplete evaluations: " + ", ".join(incomplete))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("checkpoints/v3"))
    parser.add_argument("--episodes", type=int, default=300)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("Expected positive episode count")
    run(args.root, args.episodes, args.seeds)
