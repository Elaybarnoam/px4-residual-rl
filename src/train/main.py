"""Train recurrent residual acceleration control with native PX4 SIH."""

import argparse
import csv
from dataclasses import asdict, replace
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

import torch

# Support the module invocation and the existing direct script entry point.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "src.train"

from ..environment import Environment
from ..models import GRUActorCritic
from .config import TrainingConfig
from .recurrent_ppo import RecurrentPPO


def train(config, output, px4_path=None, resume=None, reset_optimizer=False):
    torch.manual_seed(config.seed)
    torch.set_num_threads(1)
    env = Environment(
        px4_path=px4_path,
        control_hz=config.control_hz,
        episode_seconds=config.episode_seconds,
        max_acceleration=config.max_acceleration,
        reward_weights=config.reward,
        require_ground_truth=True,
        speed_factor=config.speed_factor,
        acceleration_observation=config.acceleration_observation,
    )
    model = GRUActorCritic(env.observation_space.shape[0], env.action_space.shape[0], config.hidden_dim, config.structured_feedback,
                           horizontal_symmetry=config.horizontal_symmetry)
    # Begin with zero deterministic residual; retain Gaussian exploration for PPO.
    torch.nn.init.zeros_(model.actor[-1].weight)
    torch.nn.init.zeros_(model.actor[-1].bias)
    torch.nn.init.constant_(model.log_std, config.initial_log_std)
    trainer = RecurrentPPO(model, config)
    start_episode = 0
    if resume is not None:
        checkpoint = torch.load(resume, map_location=config.device, weights_only=True)
        if checkpoint["max_acceleration"] != config.max_acceleration:
            raise ValueError("Cannot resume with a different action scale")
        model.load_state_dict(checkpoint["model_state_dict"])
        if not reset_optimizer:
            trainer.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        for group in trainer.optimizer.param_groups:
            group["lr"] = config.learning_rate
        start_episode = checkpoint["episode"]
        if config.balanced_offset is None and "rng_state" in checkpoint:
            trainer.rng.bit_generator.state = checkpoint["rng_state"]
        if config.balanced_offset is None and "torch_rng_state" in checkpoint:
            torch.set_rng_state(checkpoint["torch_rng_state"].cpu())
    output.mkdir(parents=True, exist_ok=False)
    (output / "config.json").write_text(json.dumps(asdict(config), indent=2) + "\n")

    try:
        with (output / "training.csv").open("w", newline="") as log:
            writer = None
            rollouts = []
            pending_rows = []
            update_number = 0
            for episode in range(start_episode + 1, start_episode + config.episodes + 1):
                print(f"Episode {episode}/{start_episode + config.episodes}: collecting PX4 rollout", flush=True)
                if config.balanced_offset is not None:
                    trainer.schedule_index = config.balanced_offset + episode - start_episode - 1
                for attempt in range(3):
                    if config.balanced_offset is not None:
                        torch.manual_seed(config.seed * 100000 + trainer.schedule_index)
                    try:
                        buffer, bootstrap, metrics, schedule = trainer.collect_episode(
                            env, (episode - start_episode - 1) / max(1, config.episodes - 1))
                        break
                    except (TimeoutError, RuntimeError, OSError) as error:
                        print(f"Rollout failed (attempt {attempt + 1}/3): {error}", flush=True)
                        if attempt == 2:
                            raise
                rollouts.append((buffer, bootstrap))
                pending_rows.append({"episode": episode, **metrics, "wind_schedule": json.dumps(schedule)})
                print(f"  reward={metrics['episode_reward']:.3f}  RMSE={metrics['position_rmse_m']:.3f} m  "
                      f"wind={metrics['wind_profile']}  batch={len(rollouts)}/{config.episodes_per_update}", flush=True)
                if len(rollouts) < config.episodes_per_update and episode < start_episode + config.episodes:
                    continue
                update_number += 1
                update_metrics = trainer.update_batch(rollouts)
                for row in pending_rows:
                    row.update({"update": update_number, **update_metrics})
                    if writer is None:
                        writer = csv.DictWriter(log, fieldnames=list(row))
                        writer.writeheader()
                    writer.writerow(row)
                log.flush()
                rollouts.clear()
                pending_rows.clear()

                checkpoint = {
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": trainer.optimizer.state_dict(),
                    "observation_dim": model.observation_dim,
                    "action_dim": model.action_dim,
                    "hidden_dim": model.hidden_dim,
                    "horizontal_symmetry": model.horizontal_symmetry,
                    "structured_feedback": model.structured_feedback,
                    "max_acceleration": config.max_acceleration,
                    "config": asdict(config),
                    "episode": episode,
                    "update": update_number,
                    "rng_state": trainer.rng.bit_generator.state,
                    "torch_rng_state": torch.get_rng_state(),
                }
                temporary = output / "latest.pt.tmp"
                torch.save(checkpoint, temporary)
                temporary.replace(output / "latest.pt")
                print(f"  PPO update {update_number}: {update_metrics['batch_transitions']} transitions, "
                      f"{update_metrics['ppo_epochs']} epochs, KL={update_metrics['approx_kl']:.4f}", flush=True)
    finally:
        env.close()
    print(f"Training results: {output}")


def main():
    defaults = TrainingConfig()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=defaults.episodes)
    parser.add_argument("--episodes-per-update", type=int, default=defaults.episodes_per_update)
    parser.add_argument("--curriculum", action="store_true")
    parser.add_argument("--deviation-weight", type=float, default=defaults.reward.deviation)
    parser.add_argument("--target-kl", type=float, default=defaults.target_kl)
    parser.add_argument("--reset-optimizer", action="store_true")
    parser.add_argument("--episode-seconds", type=float, default=defaults.episode_seconds)
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument("--device", default=defaults.device)
    parser.add_argument("--max-wind", type=float, default=defaults.max_wind)
    parser.add_argument("--px4-path", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--speed-factor", type=float, default=defaults.speed_factor)
    parser.add_argument("--learning-rate", type=float, default=defaults.learning_rate)
    parser.add_argument("--horizontal-symmetry", action="store_true", default=None)
    parser.add_argument("--structured-feedback", action="store_true")
    parser.add_argument("--acceleration-observation", action="store_true")
    parser.add_argument("--reward-scale", type=float, default=defaults.reward_scale)
    parser.add_argument("--initial-log-std", type=float, default=defaults.initial_log_std)
    parser.add_argument("--update-epochs", type=int, default=defaults.update_epochs)
    args = parser.parse_args()
    if args.episodes < 1 or args.episodes_per_update < 1 or args.episode_seconds <= 0 or args.max_wind < 0 or args.update_epochs < 1 or args.target_kl <= 0 or args.deviation_weight < 0:
        parser.error("Invalid episode, batch, wind, PPO, or reward configuration")
    px4_path = args.px4_path or Path(__file__).resolve().parents[2] / "third_party/PX4-Autopilot"
    if not (px4_path / "Makefile").is_file():
        parser.error(f"PX4 checkout not found at {px4_path}")
    if args.horizontal_symmetry is None and args.resume:
        args.horizontal_symmetry = torch.load(args.resume, map_location="cpu", weights_only=True).get("horizontal_symmetry", False)
    config = replace(defaults, horizontal_symmetry=bool(args.horizontal_symmetry), episodes=args.episodes, episode_seconds=args.episode_seconds,
                     episodes_per_update=args.episodes_per_update, curriculum=args.curriculum,
                     target_kl=args.target_kl, reward=replace(defaults.reward, deviation=args.deviation_weight),
                     seed=args.seed, device=args.device, max_wind=args.max_wind,
                     speed_factor=args.speed_factor, learning_rate=args.learning_rate,
                     structured_feedback=args.structured_feedback, reward_scale=args.reward_scale,
                     acceleration_observation=args.acceleration_observation,
                     initial_log_std=args.initial_log_std, update_epochs=args.update_epochs)
    output = args.output or Path("checkpoints") / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    train(config, output, px4_path, args.resume, args.reset_optimizer)


if __name__ == "__main__":
    main()
