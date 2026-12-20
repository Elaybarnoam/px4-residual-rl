"""Offline checks for the published evidence and the controller interface."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from src.controllers import PX4Residual
from src.evaluation.reproduce import read_snapshot, report
from src.models import GRUActorCritic

DATA = Path(__file__).resolve().parents[1] / "docs/data"


class ReproductionTests(unittest.TestCase):
    def test_published_results(self):
        flights, _ = read_snapshot(DATA)
        self.assertEqual(len(flights), 32)
        self.assertTrue(all(row["success"] == "False" for row in flights.values()))
        text = " ".join(report(flights).split())
        self.assertIn("Mean 53.6 47.5", text)
        self.assertIn("Relative reduction: 11.4%", text)
        self.assertIn("Mean 46.96 45.99 -0.97", text)

    def test_missing_pair_and_corrupt_trace_are_rejected(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            summary = (DATA / "advanced.csv").read_text()
            (root / "advanced.csv").write_text(summary.rsplit("\n", 2)[0] + "\n")
            with self.assertRaisesRegex(ValueError, "combination"):
                read_snapshot(root)
            (root / "advanced.csv").write_text(summary)
            lines = (DATA / "reversal.csv").read_text().splitlines()
            lines[1] = "PX4,0.0,10.0"
            (root / "reversal.csv").write_text("\n".join(lines))
            with self.assertRaisesRegex(ValueError, "RMSE mismatch"):
                read_snapshot(root)

    def test_checkpoint_restores_sequence_and_action_scale(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.pt"
            for dim, symmetry in [(9, False), (9, True), (15, False)]:
                model = GRUActorCritic(dim, structured_feedback=True, horizontal_symmetry=symmetry)
                original = PX4Residual(model.eval(), max_acceleration=.7)
                state = dict(model_state_dict=model.state_dict(), observation_dim=dim, action_dim=3,
                             hidden_dim=128, structured_feedback=True, max_acceleration=.7)
                if symmetry:
                    state["horizontal_symmetry"] = True
                torch.save(state, path)
                restored = PX4Residual.from_checkpoint(path)
                observations = np.random.default_rng(42).normal(size=(5, dim)).astype(np.float32)
                expected = np.stack([original.predict(obs) for obs in observations])
                for _ in range(2):
                    restored.reset()
                    actual = np.stack([restored.predict(obs) for obs in observations])
                    np.testing.assert_allclose(actual, expected, atol=1e-6)
                    self.assertLessEqual(float(np.abs(actual).max()), .7)
