"""Regression tests for SIH flights whose simulation clock lags the host."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np

from src.controllers import PX4Baseline
from src.environment import Environment
from src.evaluation.main import run_flight
from src.evaluation.scenarios import Scenario
from src.train.v3 import run


class EvaluationTimingTests(unittest.TestCase):
    def test_failed_suite_is_reported_after_other_variants_finish(self):
        with TemporaryDirectory() as tmp, patch("src.train.v3.subprocess.run") as evaluate:
            root = Path(tmp)
            for variant in "AB":
                folder = root / "seed_42" / variant / "0008"
                folder.mkdir(parents=True)
                (folder / "latest.pt").touch()
            evaluate.side_effect = [Mock(returncode=1), Mock(returncode=0)]
            with self.assertRaisesRegex(SystemExit, "Incomplete evaluations"):
                run(root, 8, [42])
            self.assertFalse((root / "seed_42/A/0008/evaluated").exists())
            self.assertTrue((root / "seed_42/B/0008/evaluated").exists())

    def flight(self, limit=None, tick_us=40_000, timeouts=0, armed=True):
        env = Environment(episode_seconds=limit)
        origin = dict(latitude_deg=47., longitude_deg=8., altitude_m=500.)
        bridge = Mock()
        bridge.state.return_value = np.zeros(6, dtype=np.float32)
        bridge.is_offboard_armed.return_value = armed
        bridge.read_ground_truth.side_effect = lambda: dict(
            **origin, velocity_ned=[0.] * 3, time_usec=env._stream.call_count * tick_us)
        env._stream = Mock()

        def reset():
            if env.reset.call_count <= timeouts:
                raise TimeoutError("Missing heartbeat")
            env.ground_truth_origin = origin
            env.bridge = bridge
            env._episode_active = True
            return env._observation()

        env.reset = Mock(side_effect=reset)
        scenario = Scenario("slow", (), duration=35)
        with patch("src.evaluation.main.time") as clock:
            clock.monotonic.side_effect = lambda: env.steps * .05
            _, _, result = run_flight(env, PX4Baseline(), scenario)
        self.assertFalse(env._episode_active)
        return env.steps, result

    def test_slow_sih_outlasts_old_800_step_limit(self):
        steps, result = self.flight()
        self.assertEqual(steps, 875)
        self.assertEqual(result["duration_s"], 35.)
        self.assertEqual(result["status"], "completed")

    def test_training_limit_still_truncates(self):
        steps, result = self.flight(limit=40)
        self.assertEqual(steps, 800)
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["duration_s"], 32.)

    def test_last_step_can_reach_target(self):
        _, result = self.flight(limit=35, tick_us=50_000)
        self.assertEqual(result["status"], "completed")

    def test_frozen_clock_fails(self):
        steps, result = self.flight(tick_us=0)
        self.assertEqual(steps, 100)
        self.assertIn("stalled", result["error"])

    def test_slow_progress_has_wall_time_guard(self):
        _, result = self.flight(tick_us=1_000)
        self.assertIn("wall-time budget", result["error"])

    def test_only_preflight_timeouts_are_retried(self):
        _, result = self.flight(timeouts=1)
        self.assertEqual(result["startup_attempts"], 2)
        self.assertEqual(result["status"], "completed")
        _, result = self.flight(timeouts=3)
        self.assertEqual(result["startup_attempts"], 3)
        self.assertEqual(result["status"], "failed")
        _, result = self.flight(armed=False)
        self.assertEqual(result["startup_attempts"], 1)
        self.assertIn("offboard", result["error"])
