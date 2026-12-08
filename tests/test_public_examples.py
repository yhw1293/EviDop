import json
import unittest
from pathlib import Path

from evidop.formulation import validate
from evidop.inference import messages
from evidop.ranking import fuse

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def example(name):
    return json.loads((EXAMPLES / name).read_text(encoding="utf-8"))


class PublicExamples(unittest.TestCase):
    def test_ratio_revision_keeps_anchor_constraints(self):
        actual = validate(example("06869.json"), example("app0001.json"))
        self.assertEqual(actual["m_site_total"], "1.000")
        self.assertEqual(actual["delta_from_anchor"]["Zr"], "0.008")

    def test_anchor_check_detects_changed_mn(self):
        start = example("app0001.json")
        changed = example("app0001.json")
        changed["m_site"].update(Mn="0.599", Fe="0.355")
        with self.assertRaisesRegex(ValueError, "Mn coefficient must match"):
            validate(changed, start)

    def test_averages_orders_by_candidate_id(self):
        result = fuse(example("pair_scores.json"))
        self.assertEqual(result["fused_scores"], {"candidate-a": 0.596, "candidate-b": 0.622})
        self.assertEqual(result["numerical_preference"], "candidate-a")
        self.assertEqual(result["fused_preference"], "candidate-b")

    def test_prepares_model_prompt(self):
        conversation = messages(example("app0001.json"))
        self.assertEqual([turn["role"] for turn in conversation], ["system", "user"])
        self.assertIn("Mn=0.600", conversation[1]["content"])
        self.assertIn("Experimental objective:", conversation[1]["content"])
