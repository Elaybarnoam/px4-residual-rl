import unittest

import torch

from src.environment.disturbances import balanced_schedule
from src.models.gru_actor_critic import GRUActorCritic


class V3Tests(unittest.TestCase):
    def test_recurrent_symmetry(self):
        torch.manual_seed(8)
        rotation = torch.tensor([-1., -1., 1.])
        for dim in (9, 15):
            model = GRUActorCritic(dim, structured_feedback=True, horizontal_symmetry=True)
            with torch.no_grad():
                model.feedback_gains.normal_()
            x = torch.randn(3, 12, dim)
            a, v, _ = model(x, model.initial_state(3))
            self.assertEqual(v.shape, (3, 12, 1))
            h = model.initial_state(3)
            for t in range(12):
                b, w, h = model(x[:, t:t+1] * rotation.repeat(dim // 3), h)
                torch.testing.assert_close(a.mean[:, t:t+1] * rotation, b.mean)
                torch.testing.assert_close(v[:, t:t+1], w)
            (a.mean.square().mean() + v.square().mean()).backward()
            for layer in (model.actor[-1], model.critic[-1], model.encoder[0]):
                self.assertGreater(layer.weight.grad.norm().item(), 0)

    def test_zero_bias_and_compatible_weights(self):
        old = GRUActorCritic(9, structured_feedback=True)
        model = GRUActorCritic(9, structured_feedback=True, horizontal_symmetry=True)
        model.load_state_dict(old.state_dict())
        x = torch.zeros(1, 1, 9)
        h = model.initial_state()
        with torch.no_grad():
            for _ in range(60):
                a, _, h = model(x, h)
                x[..., 6:] = a.mean.tanh()
                torch.testing.assert_close(x[..., 6:8], torch.zeros(1, 1, 2))

    def test_schedule_pairs(self):
        for seed in (42, 43, 44):
            for i in range(0, 300, 2):
                profile, wind, mass, stage = balanced_schedule(seed, i, 20, 6)
                other = balanced_schedule(seed, i+1, 20, 6)
                self.assertEqual(other, (profile, tuple((t,-n,-e) for t,n,e in wind), mass, stage))
                self.assertTrue(all(n*n + e*e <= 36.00001 for _,n,e in wind))
                self.assertEqual(sorted(wind), list(wind))
