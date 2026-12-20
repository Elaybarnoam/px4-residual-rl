"""Single-environment recurrent PPO with tanh-squashed Gaussian actions."""

import math

import numpy as np
import torch
from torch.nn import functional as F

from src.environment.disturbances import balanced_schedule, sample_curriculum_schedule, sample_wind_schedule
from .rollout_buffer import RolloutBuffer


def action_log_prob(distribution, latent_action, action_scale):
    """Log density of scale * tanh(latent_action), using a stable Jacobian."""
    log_jacobian = 2 * (math.log(2.0) - latent_action - F.softplus(-2 * latent_action))
    return (distribution.log_prob(latent_action) - log_jacobian - math.log(action_scale)).sum(dim=-1)


class RecurrentPPO:
    def __init__(self, model, config):
        self.model = model.to(config.device)
        self.config = config
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=config.learning_rate)
        self.rng = np.random.default_rng(config.seed)

    def collect_episode(self, env, progress=0.0):
        """Collect one flight without optimizing while PX4 is active."""
        config = self.config
        mass_schedule = ()
        stage = None
        if config.balanced_offset is not None:
            profile, schedule, mass_schedule, stage = balanced_schedule(
                config.seed, self.schedule_index, config.episode_seconds, config.max_wind)
        elif config.curriculum:
            profile, schedule, mass_schedule, stage = sample_curriculum_schedule(
                self.rng, config.episode_seconds, config.max_wind, progress)
        else:
            profile, schedule = sample_wind_schedule(self.rng, config.episode_seconds, config.max_wind)
        buffer = RolloutBuffer()
        errors = []
        magnitudes = []
        episode_rewards = []
        next_event = 0
        next_mass_event = 0
        wind = (0.0, 0.0)
        self.model.eval()
        try:
            observation, info = env.reset(seed=int(self.rng.integers(0, 2**31)))
            hidden = self.model.initial_state()
            start_time = info["ground_truth"]["time_usec"]
            terminated = truncated = False
            while not (terminated or truncated):
                elapsed = (info["ground_truth"]["time_usec"] - start_time) / 1e6
                while next_event < len(schedule) and elapsed >= schedule[next_event][0]:
                    _, north, east = schedule[next_event]
                    if wind != (north, east):
                        env.set_wind(north, east)
                        wind = (north, east)
                    next_event += 1
                while next_mass_event < len(mass_schedule) and elapsed >= mass_schedule[next_mass_event][0]:
                    env.set_mass(mass_schedule[next_mass_event][1])
                    next_mass_event += 1

                with torch.no_grad():
                    tensor = torch.as_tensor(observation, dtype=torch.float32, device=config.device).view(1, 1, -1)
                    distribution, value, hidden = self.model(tensor, hidden)
                    latent = distribution.sample()
                    action = config.max_acceleration * latent.tanh()
                    log_prob = action_log_prob(distribution, latent, config.max_acceleration)
                action_array = action[0, 0].cpu().numpy()
                next_observation, reward, terminated, truncated, info = env.step(action_array)
                buffer.add(observation, latent[0, 0].cpu().numpy(), log_prob.item(), value.item(), reward * config.reward_scale, terminated)
                observation = next_observation
                episode_rewards.append(reward)
                errors.append(info["true_position_error"])
                magnitudes.append(float(np.linalg.norm(action_array)))

            # Time-limit truncations bootstrap; genuine terminations do not.
            bootstrap = 0.0
            if not terminated:
                with torch.no_grad():
                    tensor = torch.as_tensor(observation, dtype=torch.float32, device=config.device).view(1, 1, -1)
                    _, next_value, _ = self.model(tensor, hidden)
                    bootstrap = next_value.item()
            metrics = {
                "wind_profile": profile,
                "curriculum_stage": stage,
                "steps": len(buffer.rewards),
                "sim_duration_s": (info["ground_truth"]["time_usec"] - start_time) / 1e6,
                "episode_reward": float(sum(episode_rewards)),
                "position_rmse_m": float(np.sqrt(np.mean(np.square(errors)))),
                "max_deviation_m": float(max(errors)),
                "mean_action_magnitude": float(np.mean(magnitudes)),
                "terminated": terminated,
            }
            return buffer, bootstrap, metrics, {"wind": schedule, "mass": mass_schedule} if config.curriculum or config.balanced_offset is not None else schedule
        finally:
            env.close()

    def update(self, buffer, bootstrap_value):
        return self.update_batch([(buffer, bootstrap_value)])

    def update_batch(self, rollouts):
        config = self.config
        batch = RolloutBuffer.batch_tensors(rollouts, config.gamma, config.gae_lambda, config.device)
        mask = batch["mask"]
        batch_size = len(rollouts)
        self.model.train()
        totals = {"actor_loss": 0.0, "critic_loss": 0.0, "entropy": 0.0,
                  "approx_kl": 0.0, "clip_fraction": 0.0, "grad_norm": 0.0}
        epochs = 0
        for _ in range(config.update_epochs):
            distribution, values, _ = self.model(batch["observations"], self.model.initial_state(batch_size))
            log_probs = action_log_prob(distribution, batch["latent_actions"], config.max_acceleration)
            log_ratio = (log_probs - batch["old_log_probs"])[mask]
            ratio = log_ratio.exp()
            kl = ((ratio - 1) - log_ratio).mean().detach()
            if epochs > 0 and kl.item() > config.target_kl:
                break
            advantages = batch["advantages"][mask]
            clipped_ratio = ratio.clamp(1 - config.clip_ratio, 1 + config.clip_ratio)
            actor_loss = -torch.minimum(ratio * advantages, clipped_ratio * advantages).mean()
            critic_loss = F.mse_loss(values.squeeze(-1)[mask], batch["returns"][mask])
            entropy = -action_log_prob(distribution, distribution.rsample(), config.max_acceleration)[mask].mean()
            loss = actor_loss + config.value_coefficient * critic_loss - config.entropy_coefficient * entropy
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite PPO loss")

            self.optimizer.zero_grad()
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), config.max_grad_norm, error_if_nonfinite=True)
            self.optimizer.step()
            epochs += 1
            with torch.no_grad():
                totals["actor_loss"] += actor_loss.item()
                totals["critic_loss"] += critic_loss.item()
                totals["entropy"] += entropy.item()
                totals["approx_kl"] += ((ratio - 1) - log_ratio).mean().item()
                totals["clip_fraction"] += ((ratio - 1).abs() > config.clip_ratio).float().mean().item()
                totals["grad_norm"] += grad_norm.item()
        return {**{name: value / epochs for name, value in totals.items()},
                "ppo_epochs": epochs, "batch_transitions": int(mask.sum().item())}
