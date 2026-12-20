"""Initial hyperparameters for single-environment residual PPO training."""

from dataclasses import dataclass

from src.environment.reward import RewardWeights


@dataclass(frozen=True)
class TrainingConfig:
    episodes: int = 20
    episodes_per_update: int = 1
    curriculum: bool = False
    target_kl: float = 0.03
    episode_seconds: float = 30.0
    control_hz: int = 20
    speed_factor: float = 1.0
    hidden_dim: int = 128
    structured_feedback: bool = False
    horizontal_symmetry: bool = False
    balanced_offset: int | None = None
    acceleration_observation: bool = False
    reward_scale: float = 1.0
    initial_log_std: float = -1.0
    max_acceleration: float = 1.0
    max_wind: float = 3.0
    learning_rate: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_ratio: float = 0.2
    value_coefficient: float = 0.5
    entropy_coefficient: float = 0.001
    max_grad_norm: float = 0.5
    update_epochs: int = 4
    seed: int = 42
    device: str = "cpu"
    reward: RewardWeights = RewardWeights()
