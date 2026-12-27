import unittest
from types import SimpleNamespace

import torch

from hybrid import ACTIONS, Branch, Hybrid, diagnose, key


class HybridTest(unittest.TestCase):
    def setUp(self):
        self.state = Branch("2 + 3", aime=True)
        self.key = key(self.state, False)
        self.p = torch.tensor([float(a in self.key[-1]) for a in ACTIONS])
        self.p /= self.p.sum()
        self.args = SimpleNamespace(k=1, temperature=0.1, strength=1.0, tau=0.75)
        self.entries = [
            {
                "key": self.key,
                "q": str(i),
                "parent": -1,
                "adv": {"reasoning": 0.5, "reflect": -0.5},
                "z": torch.tensor(v),
                "correctness_gap": 1,
            }
            for i, v in enumerate([[1.0, 0.0], [0.8, 0.6]])
        ]

    def test_retrieve(self):
        h = Hybrid(self.entries, self.args, None)
        z = self.entries[0]["z"]
        q, info = h.retrieve(self.p, z, self.key)
        self.assertEqual(len(info["neighbors"]), 1)
        self.assertEqual(info["neighbors"][0][0], "0")
        self.assertGreater(
            q[ACTIONS.index("reasoning")], self.p[ACTIONS.index("reasoning")]
        )
        self.assertTrue(torch.equal(q == 0, self.p == 0))
        self.assertAlmostEqual(float(q.sum()), 1.0)
        self.assertEqual(
            h.retrieve(self.p, z, self.key, exclude="0")[1]["neighbors"][0][0], "1"
        )
        self.assertIs(h.retrieve(self.p, -z, self.key)[0], self.p)
        self.assertIs(h.retrieve(self.p, z, key(self.state, True))[0], self.p)

    def test_mask_and_question_holdout(self):
        bad = self.state.after("reasoning", "missing box")
        plan = self.state.after("planning", "plan")
        self.assertEqual(key(bad, False)[:3], key(plan, False)[:3])
        self.assertNotEqual(key(bad, False), key(plan, False))
        self.assertEqual(diagnose(self.entries)["loo_bucket"], 1)
        self.assertIsNone(diagnose(self.entries[:1])["loo_bucket"])
