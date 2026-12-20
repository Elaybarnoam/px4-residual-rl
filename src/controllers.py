"""PX4 baseline and deterministic residual controllers for evaluation."""

from abc import ABC, abstractmethod

import numpy as np
import torch

from .models import GRUActorCritic

__all__ = ["Controller", "PX4Baseline", "PX4Residual"]


class Controller(ABC):
    """Produces an acceleration feedforward command in local NED coordinates."""

    @abstractmethod
    def reset(self) -> None:
        """Reset any controller state at the beginning of an episode."""

    @abstractmethod
    def predict(self, observation: np.ndarray) -> np.ndarray:
        """Return a three-dimensional acceleration correction in m/s²."""


class PX4Baseline(Controller):
    def reset(self) -> None:
        """PX4 owns the controller state; the baseline has no Python state."""

    def predict(self, observation: np.ndarray) -> np.ndarray:
        return np.zeros(3, dtype=np.float32)


class PX4Residual(Controller):
    """Deterministic policy with per-flight GRU state and NED acceleration output."""

    @classmethod
    def from_checkpoint(cls, path):
        """Load model weights, architecture flags and action scale on CPU."""
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        model = GRUActorCritic(
            checkpoint["observation_dim"], checkpoint["action_dim"], checkpoint["hidden_dim"],
            structured_feedback=checkpoint.get("structured_feedback", False),
            horizontal_symmetry=checkpoint.get("horizontal_symmetry", False),
        )
        model.load_state_dict(checkpoint["model_state_dict"])
        return cls(model.eval(), checkpoint["max_acceleration"])

    def __init__(
        self,
        model: GRUActorCritic,
        max_acceleration: float = 1.0,
    ):
        if model.action_dim != 3:
            raise ValueError("PX4 requires three NED acceleration corrections")
        if not np.isfinite(max_acceleration) or max_acceleration <= 0:
            raise ValueError("max_acceleration must be finite and positive")

        self.model = model
        self.max_acceleration = max_acceleration
        self.reset()

    def reset(self) -> None:
        self.hidden_state = self.model.initial_state()

    @torch.no_grad()
    def predict(self, observation: np.ndarray) -> np.ndarray:
        parameter = next(self.model.parameters())
        observation = torch.as_tensor(
            observation,
            dtype=parameter.dtype,
            device=parameter.device,
        ).reshape(1, 1, -1)

        distribution, _, self.hidden_state = self.model(
            observation,
            self.hidden_state,
        )

        action = torch.tanh(distribution.mean) * self.max_acceleration
        return action[0, 0].to(device="cpu", dtype=torch.float32).numpy()
