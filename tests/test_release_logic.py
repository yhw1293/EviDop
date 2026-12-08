import csv
import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

from evidop.formulation import validate
from evidop.ranking import fuse
from evidop.replay import jacs30, nlma30, qa71, ranking72


ROOT = Path(__file__).resolve().parents[1]
QA_MODELS = ("finetuned_qwen3_32b", "base_qwen3_32b", "qwen_plus", "deepseek_v3_2")


class ReleaseLogic(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory(prefix="evidop-test-", dir=ROOT)
        self.addCleanup(temporary.cleanup)
        self.data = Path(temporary.name)

    def write_rows(self, filename, rows):
        with (self.data / filename).open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)

    def test_composition_constraints(self):
        anchor = {"m_site": {"Mn": "0.60", "Fe": "0.39", "Mg": "0.01"}}
        valid = {"m_site": {**anchor["m_site"], "Zn": "0"}}
        self.assertEqual(validate(valid, anchor)["m_site"], anchor["m_site"])
        variants = (
            ({"Fe": "0.38", "Xx": "0.01"}, "Invalid element symbol"),
            ({"Fe": "0.38", "Zn": "0.01"}, "nonzero elements must match"),
            ({"Mn": "0.59", "Fe": "0.40"}, "Mn coefficient must match"),
            ({"Fe": "0.38"}, "expected 1"),
        )
        for changes, error in variants:
            with self.subTest(changes=changes), self.assertRaisesRegex(ValueError, error):
                validate({"m_site": {**anchor["m_site"], **changes}}, anchor)

    def test_fusion_ties_and_weight_endpoints(self):
        pair = {
            "a": "A", "b": "B",
            "numerical": {"A": "0.6", "B": "0.5"},
            "language_ab": {"A": "0.2", "B": "0.8"},
            "language_ba": {"B": "0.6", "A": "0.4"},
        }
        result = fuse(pair)
        self.assertEqual(result["language_mean"], {"A": 0.3, "B": 0.7})
        self.assertEqual(result["fused_scores"], {"A": 0.54, "B": 0.54})
        self.assertIsNone(result["fused_preference"])
        self.assertEqual(fuse(pair, 0)["fused_preference"], "A")
        self.assertEqual(fuse(pair, 1)["fused_preference"], "B")
        with self.assertRaisesRegex(ValueError, "language_weight"):
            fuse(pair, "1.01")

        boundary = deepcopy(pair)
        boundary["numerical"]["B"] = "0.599999999999"
        self.assertIsNone(fuse(boundary, 0)["fused_preference"])
        boundary["numerical"]["B"] = "0.599999999998"
        self.assertEqual(fuse(boundary, 0)["fused_preference"], "A")

    def test_nlma_paired_summary_and_score_range(self):
        filename = "NLMA30_task_scores.csv"
        rows = [
            {"task_id": index, "base_score": "0.2" if index < 10 else "0.7",
             "finetuned_score": "0.8" if index < 10 else "0.6"}
            for index in range(30)
        ]
        self.write_rows(filename, rows)
        self.assertEqual(nlma30(self.data), {
            "tasks": 30, "base_mean": 0.533333,
            "fine_tuned_mean": 0.666667, "mean_paired_difference": 0.133333,
        })
        rows[0]["finetuned_score"] = "1.8"
        self.write_rows(filename, rows)
        with self.assertRaisesRegex(ValueError, "finetuned_score must be between 0 and 1"):
            nlma30(self.data)

    def test_csv_rejects_duplicate_headers(self):
        path = self.data / "NLMA30_task_scores.csv"
        path.write_text("task_id,base_score,finetuned_score,finetuned_score\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "duplicate column names"):
            nlma30(self.data)

    def test_qa_missing_model_choice_and_blank_key(self):
        filename = "QA71_item_results.csv"
        rows = []
        for index in range(71):
            row = {"question_id": index, "reference_choice": " a "}
            for model in QA_MODELS:
                row[f"{model}_choice"] = "A" if index == 0 else ""
                row[f"{model}_correct"] = int(index == 0)
            rows.append(row)
        self.write_rows(filename, rows)
        self.assertEqual(qa71(self.data)["results"][QA_MODELS[0]], {"correct": 1, "percent": 1.4})
        rows[1]["reference_choice"] = ""
        self.write_rows(filename, rows)
        with self.assertRaisesRegex(ValueError, "Invalid reference choice for 1"):
            qa71(self.data)

    def test_ranking_replays_three_conditions_and_rejects_bad_flag(self):
        filename = "Ranking72_paired_scores.csv"
        rows = []
        for index in range(72):
            yes = index < 59
            row = {
                "pair_id": index, "a_id": "A", "b_id": "B", "gold": "A",
                "scorer_a": "0.55" if yes else "0.49",
                "scorer_b": "0.45" if yes else "0.51",
                "scorer_correct": int(yes),
                "language_scorer": "synthetic scorer",
                "fixed_nlma_generator": "synthetic report generator",
            }
            expected = {
                "no_nlma": index < 61,
                "with_nlma": index < 65 and index != 59,
            }
            for mode, correct in expected.items():
                row.update({
                    f"{mode}_ab_a": "0.85" if correct else "0.25",
                    f"{mode}_ab_b": "0.25" if correct else "0.85",
                    f"{mode}_ba_b": "0.15" if correct else "0.75",
                    f"{mode}_ba_a": "0.75" if correct else "0.15",
                    f"{mode}_mean_fused_correct": int(correct),
                })
            rows.append(row)
        self.write_rows(filename, rows)
        summary = ranking72(self.data)
        self.assertEqual(
            [summary[key] for key in ("numerical_only_correct", "fused_without_nlma_correct",
                                      "fused_with_nlma_correct", "numerical_to_with_nlma_corrected",
                                      "numerical_to_with_nlma_reversed")],
            [59, 61, 64, 5, 0],
        )
        rows[59]["with_nlma_mean_fused_correct"] = 1
        self.write_rows(filename, rows)
        with self.assertRaisesRegex(ValueError, "Stored with_nlma_mean_fused flag disagrees in 59"):
            ranking72(self.data)

    def jacs_rows(self):
        rows = []
        for index in range(30):
            starting = {0: "0.015", 1: "0.014", 2: "0.03"}.get(index, "0.02")
            for attempt in range(1, 7):
                valid = (index, attempt) != (3, 1)
                distance = {
                    (0, 1): "0.015", (0, 2): "0", (1, 1): "0.009",
                    (2, 1): "0.015", (4, 5): "0.014", (4, 6): "0.013",
                }.get((index, attempt), "0.025")
                rows.append({"start_id": f"S{index}", "sample": attempt, "valid": int(valid),
                             "start_distance": starting, "distance": distance if valid else "",
                             "exact": int(distance == "0")})
        return rows

    def test_jacs_threshold_is_strict_and_each_start_counts_once(self):
        filename = "JACS_display180_outputs.csv"
        rows = self.jacs_rows()
        expected = {
            "starts": 30, "outputs": 180, "valid_outputs": 179,
            "first_attempts": {"closer": 2, "not_closer": 27, "invalid": 1},
            "exact_matches": [{"start_id": "S0", "attempt": 2}],
            "starts_crossing_d_0p015": 2,
        }
        self.write_rows(filename, rows[::-1])
        self.assertEqual(jacs30(self.data), expected)
        translated = dict(zip(rows[0], ("起点", "次序", "合规", "起点 d", "输出 d", "精确")))
        self.write_rows(filename, [{translated[k]: v for k, v in row.items()} for row in rows])
        self.assertEqual(jacs30(self.data), expected)

    def test_jacs_rejects_contradictory_data(self):
        filename = "JACS_display180_outputs.csv"
        variants = (
            ({"start_distance": "0.016"}, "Inconsistent starting distances"),
            ({"distance": "-0.01"}, "Distances must be nonnegative"),
            ({"exact": 0}, "Exact-match flag conflicts"),
            ({"distance": "0.01"}, "Exact-match flag conflicts"),
            ({"sample": 1}, "Duplicate attempt"),
        )
        for changes, error in variants:
            with self.subTest(changes=changes), self.assertRaisesRegex(ValueError, error):
                rows = self.jacs_rows()
                rows[1].update(changes)
                self.write_rows(filename, rows)
                jacs30(self.data)
