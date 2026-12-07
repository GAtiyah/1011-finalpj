import random
import unittest
from types import SimpleNamespace

import torch

from src.answers import parse_answer
from src.rollouts import sample_ab, stopped_row
from src.traces import reasoning_length, select_site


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
        selected, count, eligible = select_site(steps, {1, 2}, .5, .05, random.Random(0))
        self.assertEqual((selected["position"], count, eligible), (2, 2, 1))
        self.assertIsNone(select_site(steps, {1}, 1, .05, random.Random(0))[0])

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
