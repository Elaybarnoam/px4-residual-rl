"""Gymnasium wrapper for a single stock PX4 SIH flight."""

import time

import gymnasium as gym
import numpy as np
from pymavlink import mavutil

from .coordinates import position_ned
from .reward import RewardWeights, calculate_reward
from .px4_bridge import PX4Bridge
from .simulator import Simulator


class Environment(gym.Env):
    """Position holding in local NED coordinates, with optional acceleration feedforward.

    Each step represents a wall-clock control interval at 1x simulation speed.
    PX4 runs continuously between calls; this is not a lockstep simulator.
    With episode_seconds=None the caller owns the time limit (SIH evaluation).
    """

    def __init__(self, px4_path=None, altitude=3.0, control_hz=20,
                 episode_seconds=30, max_acceleration=1.0, reward_weights=None,
                 require_ground_truth=False, speed_factor=1.0, acceleration_observation=False):
        super().__init__()
        if altitude <= 0 or control_hz < 10 or (episode_seconds is not None and episode_seconds <= 0) or max_acceleration <= 0:
            raise ValueError("Altitude, duration and acceleration must be positive; control_hz must be at least 10")
        if not np.isfinite(speed_factor) or speed_factor < 1:
            raise ValueError("speed_factor must be finite and at least one")
        self.speed_factor = speed_factor
        self.simulator = Simulator(px4_path, speed_factor)
        self.bridge = None
        self.altitude = altitude
        self.dt = 1 / control_hz
        self.max_steps = None if episode_seconds is None else int(np.ceil(episode_seconds * control_hz))
        self.action_space = gym.spaces.Box(-max_acceleration, max_acceleration, (3,), dtype=np.float32)
        self.acceleration_observation = acceleration_observation
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (15 if acceleration_observation else 9,), dtype=np.float32)
        self.reward_weights = reward_weights or RewardWeights()
        self.require_ground_truth = require_ground_truth
        self.target = np.zeros(3, dtype=np.float32)
        self.ground_truth_origin = None
        self.target_offset_ned = np.zeros(3, dtype=np.float32)
        self.steps = 0
        self.last_action = np.zeros(3, dtype=np.float32)
        self._episode_active = False

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.close()
        try:
            self.bridge = PX4Bridge()
            self.simulator.start()
            check = self.simulator.check_running
            self.bridge.connect(check, timeout=35 if getattr(self.simulator, "prebuilt", False) else 300)
            self.bridge.set_message_rate(mavutil.mavlink.MAVLINK_MSG_ID_LOCAL_POSITION_NED, 50, check)
            self.bridge.set_message_rate(mavutil.mavlink.MAVLINK_MSG_ID_ESTIMATOR_STATUS, 5, check)
            if self.acceleration_observation:
                self.bridge.set_message_rate(mavutil.mavlink.MAVLINK_MSG_ID_POSITION_TARGET_LOCAL_NED, 50, check)
            flags = mavutil.mavlink.ESTIMATOR_POS_HORIZ_ABS | mavutil.mavlink.ESTIMATOR_POS_VERT_ABS
            self.bridge.wait_for(
                lambda msg: msg.get_type() == "ESTIMATOR_STATUS" and msg.flags & flags == flags,
                60, check,
            )
            self.bridge.wait_for(lambda msg: msg.get_type() == "LOCAL_POSITION_NED", 5, check)
            # Register the physical target against the preflight ground-truth position.
            self.ground_truth_origin = self.bridge.read_ground_truth()
            self.target_offset_ned = np.array([0, 0, -self.altitude], dtype=np.float32)
            self.target = self.bridge.state()[:3].copy() + self.target_offset_ned

            # Stream setpoints before requesting offboard mode.
            zero = np.zeros(3, dtype=np.float32)
            self._stream(zero, 2.0)
            self.bridge.enter_offboard(check)
            self._stream(zero, 0.2)
            self.bridge.arm(check)
            deadline = time.monotonic() + 30
            stable_since = None
            while time.monotonic() < deadline:
                self._stream(zero, self.dt)
                if not self.bridge.is_offboard_armed():
                    stable_since = None
                    continue
                state = self.bridge.state()
                stable = np.linalg.norm(state[:3] - self.target) < 0.2 and np.linalg.norm(state[3:]) < 0.2
                if not stable:
                    stable_since = None
                elif stable_since is None:
                    stable_since = time.monotonic()
                elif time.monotonic() - stable_since >= 2 / self.speed_factor:
                    break
            else:
                raise TimeoutError("PX4 did not reach stable hover within 30 seconds")

            self.steps = 0
            self.last_action = zero.copy()
            self._episode_active = True
            observation, info = self._observation()
            self._reward_state(observation, info)
            return observation, info
        except BaseException:
            self.close()
            raise

    def _stream(self, acceleration, duration):
        end = time.monotonic() + duration / self.speed_factor
        while True:
            self.simulator.check_running()
            self.bridge.send_position(self.target, acceleration)
            interval_end = min(end, time.monotonic() + self.dt / self.speed_factor)
            while time.monotonic() < interval_end:
                self.bridge.receive(max(0, interval_end - time.monotonic()))
            if time.monotonic() >= end:
                return

    def _observation(self):
        state = self.bridge.state()
        error = self.target - state[:3]
        observation = np.concatenate((error, state[3:], self.last_action)).astype(np.float32)
        if self.acceleration_observation:
            observation = np.concatenate((observation, self.bridge.acceleration_features()))
        return observation, {"position_ned": state[:3].copy(), "velocity_ned": state[3:].copy(),
                             "target_ned": self.target.copy(), "position_error": float(np.linalg.norm(error)),
                             "ground_truth": self.bridge.read_ground_truth(),
                             "ground_truth_origin": self.ground_truth_origin,
                             "target_offset_ned": self.target_offset_ned.copy()}

    def _reward_state(self, observation, info):
        truth = info["ground_truth"]
        origin = info["ground_truth_origin"]
        if truth is not None and origin is not None:
            error = self.target_offset_ned - position_ned(truth, origin)
            velocity = np.asarray(truth["velocity_ned"])
            info["true_position_error"] = float(np.linalg.norm(error))
            return error, velocity
        if self.require_ground_truth:
            raise RuntimeError("SIH ground truth is required for the training reward")
        return observation[:3], observation[3:6]

    def step(self, action):
        if not self._episode_active:
            raise RuntimeError("Call reset() before stepping the environment")
        action = np.asarray(action, dtype=np.float32)
        if not self.action_space.contains(action):
            raise ValueError(f"Expected a bounded three-dimensional NED acceleration, got {action}")
        previous_action = self.last_action.copy()
        try:
            self._stream(action, self.dt)
            self.last_action = action.copy()
            observation, info = self._observation()
            error, velocity = self._reward_state(observation, info)
        except BaseException:
            self.close()
            raise
        self.steps += 1
        terminated = not self.bridge.is_offboard_armed()
        truncated = self.max_steps is not None and self.steps >= self.max_steps
        self._episode_active = not (terminated or truncated)
        reward = calculate_reward(error, velocity, action, previous_action, terminated, self.reward_weights)
        return observation, reward, terminated, truncated, info

    def set_wind(self, north, east):
        if not self._episode_active:
            raise RuntimeError("Reset the environment before setting wind")
        if not np.isfinite([north, east]).all():
            raise ValueError("Wind components must be finite")
        def maintain_setpoint():
            self.simulator.check_running()
            self.bridge.send_position(self.target, self.last_action)

        try:
            self.bridge.set_parameter("SIH_WIND_N", north, maintain_setpoint)
            self.bridge.set_parameter("SIH_WIND_E", east, maintain_setpoint)
        except BaseException:
            self.close()
            raise

    def set_mass(self, mass_kg):
        """Apply an SIH mass-only disturbance while maintaining offboard setpoints."""
        if not self._episode_active:
            raise RuntimeError("Reset the environment before changing simulated mass")
        if not np.isfinite(mass_kg) or mass_kg <= 0:
            raise ValueError("Simulated mass must be finite and positive")

        def maintain_setpoint():
            self.simulator.check_running()
            self.bridge.send_position(self.target, self.last_action)

        try:
            self.bridge.set_parameter("SIH_MASS", mass_kg, maintain_setpoint)
        except BaseException:
            self.close()
            raise

    def close(self):
        self._episode_active = False
        if self.bridge is not None:
            self.bridge.close()
            self.bridge = None
        self.simulator.close()
