"""Recurrent actor-critic for a continuous residual acceleration policy."""

import torch
from torch import nn
from torch.distributions import Normal


class GRUActorCritic(nn.Module):
    def __init__(
        self,
        observation_dim: int,
        action_dim: int = 3,
        hidden_dim: int = 128,
        structured_feedback: bool = False,
        horizontal_symmetry: bool = False,
    ):
        super().__init__()

        if horizontal_symmetry and (observation_dim not in (9, 15) or action_dim != 3):
            raise ValueError("Horizontal symmetry requires NED triplets")
        self.horizontal_symmetry = horizontal_symmetry
        self.observation_dim = observation_dim
        self.action_dim = action_dim
        self.hidden_dim = hidden_dim
        self.structured_feedback = structured_feedback
        if structured_feedback:
            if observation_dim < 6 or action_dim != 3:
                raise ValueError("Structured feedback requires NED error and velocity observations")
            self.feedback_gains = nn.Parameter(torch.zeros(3 if observation_dim >= 15 else 2, 2))

        self.encoder = nn.Sequential(
            nn.Linear(observation_dim, 64),
            nn.SiLU(),
            nn.Linear(64, 64),
            nn.SiLU(),
        )

        self.gru = nn.GRU(
            input_size=64,
            hidden_size=hidden_dim,
            batch_first=True,
        )

        self.actor = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.SiLU(),
            nn.Linear(64, action_dim),
        )

        self.critic = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.SiLU(),
            nn.Linear(64, 1),
        )

        self.log_std = nn.Parameter(torch.full((action_dim,), -1.0))

    def initial_state(self, batch_size: int = 1) -> torch.Tensor:
        parameter = next(self.parameters())
        return parameter.new_zeros((1, (2 if self.horizontal_symmetry else 1) * batch_size, self.hidden_dim))

    def forward(
        self, observations: torch.Tensor, hidden_state: torch.Tensor
    ) -> tuple[Normal, torch.Tensor, torch.Tensor]:
        """Process observations shaped (batch, timesteps, observation_dim).

        The Gaussian distribution describes unconstrained actions. The controller
        applies the action bounds during inference; PPO must account for the
        transformation when computing log probabilities during training.
        """
        if self.horizontal_symmetry:
            # Rotate the entire observation history by 180 degrees about Down.
            # Keep independent recurrent histories with the same parameters.
            rotation = observations.new_tensor([-1., -1., 1.])
            mirrored = observations * rotation.repeat(self.observation_dim // 3)
            observations = torch.cat((observations, mirrored), dim=0)
        encoded = self.encoder(observations)
        features, hidden_state = self.gru(encoded, hidden_state)

        mean = self.actor(features)
        if self.structured_feedback:
            # Share the horizontal gains across north/east. Learn both gain pairs
            # from PPO, starting with no contribution to the baseline controller.
            p = self.feedback_gains[0][[0, 0, 1]]
            v = self.feedback_gains[1][[0, 0, 1]]
            mean = mean + 4.0 * (p * observations[..., :3] - v * observations[..., 3:6])
            if self.observation_dim >= 15:
                disturbance = self.feedback_gains[2][[0, 0, 1]]
                mean = mean - 4.0 * disturbance * observations[..., 12:15]
        value = self.critic(features)
        if self.horizontal_symmetry:
            direct, mirrored = mean.chunk(2, dim=0)
            mean = (direct + mirrored * rotation) / 2
            value = sum(value.chunk(2, dim=0)) / 2
        std = self.log_std.exp().expand_as(mean)
        distribution = Normal(mean, std)

        return distribution, value, hidden_state
