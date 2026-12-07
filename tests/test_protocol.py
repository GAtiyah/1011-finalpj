import random
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import torch

from src.answers import parse_answer
from src.analysis import fork_influence, split_half
from src.pilot import checkpoint, quality_summary
from src.rollouts import sample_ab, stopped_row
from src.traces import reasoning_length, select_sites, token_category


class AnswerTests(unittest.TestCase):
    def test_first_boundary_and_last_value(self):
        text = "#### 1,200\ncalculation\n#### 1200.0\n"
        self.assertEqual(parse_answer(text), {
            "boundary": 0, "source": "####", "answer": "1200", "conflict": False,
        })
        text = "work\n#### 2\nthen\n#### 3"
        self.assertEqual(parse_answer(text)["boundary"], 5)
        self.assertEqual(parse_answer(text)["answer"], "3")

    def test_boxed_fraction_and_conflict(self):
        text = r"so \(\boxed{\frac{1}{2}}\)."
        self.assertEqual(parse_answer(text)["answer"], "1/2")
        self.assertEqual(parse_answer(text)["boundary"], text.index(r"\boxed"))
        self.assertTrue(parse_answer("#### -.25\n" + text)["conflict"])
        self.assertFalse(parse_answer("#### 1/2\n" + text)["conflict"])
        self.assertEqual(parse_answer(r"Use \boxed{4} first." + "\n#### −5")["answer"], "-5")

    def test_invalid_markers(self):
        for text in ("12", "#### 1,20", "#### 1/0", r"\boxed{\frac{1}{2}", r"\boxed{4} then 8"):
            with self.subTest(text=text):
                self.assertIsNone(parse_answer(text)["answer"])


class GenerationTests(unittest.TestCase):
    def test_stop_per_row(self):
        eos = [151645, 151643]
        for ids, expected in (
            ([9, 151645, 151643], ([9, 151645], "eos", 151645)),
            ([151643, 151643, 151643], ([151643], "eos", 151643)),
            ([7, 8, 9], ([7, 8, 9], "length", None)),
            ([7, 8, 151643], ([7, 8, 151643], "eos", 151643)),
        ):
            self.assertEqual(stopped_row(ids, eos, 3), expected)
        with self.assertRaises(ValueError):
            stopped_row([8], eos, 3)

    def test_marker_inside_token(self):
        tokens = ["work", "\n##", "## 12"]
        tokenizer = SimpleNamespace(decode=lambda ids, **kwargs: "".join(tokens[i] for i in ids))
        text = "".join(tokens)
        self.assertEqual(reasoning_length(tokenizer, [0, 1, 2], text, text.index("####")), 1)

    def test_filter_after_entropy_ranking(self):
        def step(pos, entropy, p):
            return {"position": pos, "entropy": entropy, "candidates": [
                {"id": 1}, {"id": 2, "probability": p}, {"id": 3}
            ]}
        steps = [step(1, 2, .049), step(2, 1, .05), step(3, 1, .5)]
        selected, count, eligible = select_sites(steps, {1, 2}, .5, .05, random.Random(0), 2)
        self.assertEqual(([s["position"] for s in selected], count, eligible), ([2], 2, 1))
        self.assertEqual(select_sites(steps, {1}, 1, .05, random.Random(0), 2)[0], [])
        both = select_sites(steps, {1, 2}, 1, .05, random.Random(0), 2)[0]
        self.assertEqual({s["position"] for s in both}, {2, 3})

    def test_forced_prefix_and_full_response_scoring(self):
        # The prompt contains an EOS, and the numerical marker spans the fork.
        def generate(input_ids, **kwargs):
            self.assertEqual(input_ids.tolist(), [[151643, 10, 20], [151643, 10, 21]])
            return torch.cat((input_ids, torch.tensor([[151645, 151643], [40, 41]])), dim=1)

        pieces = {10: "#### ", 20: "12", 21: "18", 40: " ", 41: " "}
        model = SimpleNamespace(device="cpu", generate=generate)
        tokenizer = SimpleNamespace(decode=lambda ids, **kwargs: "".join(pieces[i] for i in ids))
        config = SimpleNamespace(eos_token_id=[151645, 151643], max_new_tokens=2)
        site = {"position": 2, "candidates": [{"rank": "A", "id": 20}, {"rank": "B", "id": 21}]}
        rows = sample_ab(model, tokenizer, [151643], [10, 20, 151645], site, config, 1, 1011, "train", 0, "12")
        self.assertEqual([(r["answer"], r["valid"]) for r in rows], [("12", True), ("18", False)])
        self.assertEqual([r["effective_length"] for r in rows], [1, 2])


class PilotTests(unittest.TestCase):
    def test_token_categories(self):
        for token, category in [(" First", "word"), (" 12", "number"), ("+", "operator"),
                                (r"\times", "operator"), (" ", "format_other"), (".", "format_other")]:
            self.assertEqual(token_category(token), category)

    def test_interrupted_batch_replays_once(self):
        def batch():
            return [{"candidate": c, "repeat": i} for c in "AB" for i in range(1, 9)]
        with TemporaryDirectory() as directory:
            path = Path(directory) / "train-5950-pos-25-AB.json"
            with patch.object(Path, "replace", side_effect=InterruptedError), self.assertRaises(InterruptedError):
                checkpoint(path, batch)
            self.assertFalse(path.exists())
            recovered = checkpoint(path, batch)
            self.assertEqual(checkpoint(path, lambda: self.fail("regenerated a committed batch")), recovered)
            self.assertEqual(len({(r["candidate"], r["repeat"]) for r in recovered}), 16)

    def test_influence_and_split_half(self):
        self.assertEqual(fork_influence(["12"] * 4, ["12"] * 4), 0)
        self.assertEqual(fork_influence(["12"] * 4, ["18"] * 4), 1)
        self.assertLess(fork_influence(["1", "2"], ["1", "2"]), 0)
        rows = [{"split": "train", "row_index": 0, "position": pos, "candidate": c, "repeat": i,
                 "valid": True, "answer": "18" if pos == 2 and c == "B" else "12"}
                for pos in (1, 2) for c in "AB" for i in range(1, 9)]
        self.assertAlmostEqual(split_half(rows)["pearson_across_sites"], 1.0)
        for row in rows:
            if row["position"] == 2 and row["candidate"] == "A" and row["repeat"] <= 3:
                row.update(valid=False, answer=None)
        self.assertEqual(split_half(rows)["paired_usable_sites"], 1)
        self.assertIsNone(split_half(rows)["pearson_across_sites"])

    def test_quality_denominators(self):
        site = {"probability_mass": .8, "c_eligible": True, "replay_argmax": 1, "candidates": [{"id": 1}]}
        ref = {"argmax_mismatches": [], "source": "####", "stop_reason": "eos"}
        traces = [{"sites": [site], "status": "selected", "reference": ref, "pilot_question": {"row_index": 4}},
                  {"sites": [], "status": "no_eligible_site", "reference": ref, "pilot_question": {"row_index": 7}}]
        rows = [{"candidate": "A", "valid": True, "answer": "12", "stop_reason": "eos", "effective_length": 4,
                 "source": "####", "row_index": 4},
                {"candidate": "B", "valid": False, "answer": "18", "stop_reason": "length", "effective_length": 8,
                 "source": "####", "row_index": 4}]
        summary = quality_summary(traces, [{"seconds": 2, "rows": rows}])
        self.assertEqual((summary["questions"], summary["questions_with_sites"]), (2, 1))
        self.assertEqual((summary["parse_rate"], summary["valid_rate"], summary["truncation_rate"]), (1, .5, .5))
        self.assertEqual(summary["rollout_tokens_per_second"], 6)
        self.assertEqual(summary["by_question"][1]["rollouts"], 0)
