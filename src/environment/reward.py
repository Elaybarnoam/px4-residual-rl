"""Reward for position holding with bounded, smooth residual corrections."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RewardWeights:
    position: float = 4.0
    velocity: float = 0.5
    action: float = 0.02
    smoothness: float = 0.05
    termination: float = 25.0
    deviation: float = 0.0
    tolerance: float = 0.25


def calculate_reward(error, velocity, action, previous_action, terminated, weights):
    change = action - previous_action
    cost = (
        weights.position * np.dot(error, error)
        + weights.velocity * np.dot(velocity, velocity)
        + weights.action * np.dot(action, action)
        + weights.smoothness * np.dot(change, change)
        + weights.deviation * max(0.0, np.linalg.norm(error) - weights.tolerance) ** 2
    )
    return -float(cost) - (weights.termination if terminated else 0.0)
