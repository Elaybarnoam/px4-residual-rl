"""One complete recurrent episode and generalized advantage estimation."""

import numpy as np
import torch


class RolloutBuffer:
    def __init__(self):
        self.observations = []
        self.latent_actions = []
        self.log_probs = []
        self.values = []
        self.rewards = []
        self.terminated = []

    def add(self, observation, latent_action, log_prob, value, reward, terminated):
        self.observations.append(np.asarray(observation, dtype=np.float32).copy())
        self.latent_actions.append(np.asarray(latent_action, dtype=np.float32).copy())
        self.log_probs.append(float(log_prob))
        self.values.append(float(value))
        self.rewards.append(float(reward))
        self.terminated.append(bool(terminated))

    def advantages(self, bootstrap_value, gamma, gae_lambda):
        advantages = np.zeros(len(self.rewards), dtype=np.float32)
        next_advantage = 0.0
        next_value = bootstrap_value
        for index in reversed(range(len(self.rewards))):
            continuation = 1.0 - float(self.terminated[index])
            delta = self.rewards[index] + gamma * next_value * continuation - self.values[index]
            next_advantage = delta + gamma * gae_lambda * continuation * next_advantage
            advantages[index] = next_advantage
            next_value = self.values[index]
        return advantages, advantages + np.asarray(self.values, dtype=np.float32)

    def tensors(self, bootstrap_value, gamma, gae_lambda, device):
        return self.batch_tensors([(self, bootstrap_value)], gamma, gae_lambda, device)

    @staticmethod
    def batch_tensors(rollouts, gamma, gae_lambda, device):
        """Pad independent flight sequences; normalize advantages over valid transitions only."""
        if not rollouts or any(not buffer.rewards for buffer, _ in rollouts):
            raise ValueError("Cannot optimize empty rollouts")
        lengths = torch.tensor([len(buffer.rewards) for buffer, _ in rollouts], device=device)
        mask = torch.arange(int(lengths.max().item()), device=device)[None, :] < lengths[:, None]
        fields = {key: [] for key in ("observations", "latent_actions", "old_log_probs", "advantages", "returns")}
        for buffer, bootstrap in rollouts:
            advantages, returns = buffer.advantages(bootstrap, gamma, gae_lambda)
            for name, values in zip(fields, (buffer.observations, buffer.latent_actions, buffer.log_probs, advantages, returns)):
                fields[name].append(torch.as_tensor(np.asarray(values), dtype=torch.float32, device=device))
        batch = {name: torch.nn.utils.rnn.pad_sequence(values, batch_first=True) for name, values in fields.items()}
        valid_advantages = batch["advantages"][mask]
        if valid_advantages.numel() > 1:
            batch["advantages"][mask] = (valid_advantages - valid_advantages.mean()) / (valid_advantages.std(unbiased=False) + 1e-8)
        batch["mask"] = mask
        return batch
