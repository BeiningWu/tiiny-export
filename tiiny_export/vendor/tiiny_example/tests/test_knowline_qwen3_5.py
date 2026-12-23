"""CPU checks for KnowLine label scoring, chunk boundaries and image positions."""

from collections import defaultdict
from unittest import TestCase
from unittest.mock import MagicMock

import torch

from tiiny_example.jev.knowline_qwen3_5.decision import answer, render
from tiiny_example.jev.knowline_qwen3_5.model import KnowLineModel


class KnowLineTests(TestCase):
    def setUp(self):
        self.model = KnowLineModel.__new__(KnowLineModel)
        self.model.config = {"image_token_id": 7, "spatial_merge_size": 2}
        self.model.context_length = 16
        self.model.prefill_length = 4
        self.model.embedding_weight = torch.arange(16).reshape(8, 2).half()
        self.model.tokenizer = MagicMock()
        self.model.labels = ["A", "B"]
        self.model.label_ids = [5, 2]
        self.model.prefill = MagicMock(kernel_seconds=0.001)
        self.model.tokenizer.apply_chat_template.side_effect = lambda turns, **kw: (
            turns[-1]["content"] + "\nassistant\n"
        )

    def test_chunked_decisions_reset_once_per_question(self):
        self.model.tokenizer.encode.return_value = [0, 1, 2, 3, 4]
        logits = torch.zeros(1, 1, 8)
        logits[..., 0] = 20  # Outside the candidate set.
        logits[..., 5] = 1
        self.model.prefill.run_named.side_effect = [{}, {"logits": logits}] * 2
        request = {
            "state": "Broken item",
            "questions": {
                "refund": {"type": "noul"},
                "team": {"type": "choice", "criteria": {"returns": None, "sales": None}},
            },
        }
        result, stats = self.model.decide(request)
        self.assertEqual(result["usage"], {"input_tokens": 10, "output_tokens": 2})
        self.assertEqual(result["answers"]["team"]["choice"], "returns")
        self.assertAlmostEqual(result["answers"]["refund"]["noul"], 0.73105858)
        self.assertEqual(stats["chunks"], 4)
        calls = self.model.prefill.method_calls
        self.assertEqual([name for name, _, _ in calls], ["reset_caches", "run_named", "run_named"] * 2)
        for first, last in (calls[1:3], calls[4:6]):
            self.assertEqual(first.kwargs["outputs"], ())
            self.assertEqual(last.kwargs["outputs"], ("logits",))
            head, tail = first.args[0], last.args[0]
            self.assertEqual((head["valid"].item(), head["current"].item()), (0, 4))
            self.assertEqual((tail["valid"].item(), tail["current"].item()), (4, 1))
            self.assertEqual(tail["linear_mask"].tolist(), [[1, 0, 0, 0]])
            self.assertEqual(tail["width_position_ids"].tolist(), [4, 0, 0, 0])
            self.assertEqual(tail["hidden"][:, 1:].count_nonzero(), 0)

    def test_image_order_and_positions(self):
        self.model.tokenizer.encode.return_value = [1, 7, 2, 7, 3]
        images = [torch.full((4, 2), 23.0).half(), torch.full((1, 2), 42.0).half()]
        grids = torch.tensor([[1, 4, 4], [1, 2, 2]])
        hidden, positions = self.model._prepare_inputs("prompt", images, grids, defaultdict(float))
        torch.testing.assert_close(hidden[0, 1:5], images[0])
        torch.testing.assert_close(hidden[0, 6:7], images[1])
        self.assertEqual(
            positions[:, 0].tolist(),
            [
                [0, 1, 1, 1, 1, 3, 4, 5],
                [0, 1, 1, 2, 2, 3, 4, 5],
                [0, 1, 2, 1, 2, 3, 4, 5],
            ],
        )
        self.model.context_length = 7
        with self.assertRaisesRegex(ValueError, "got 8"):
            self.model._prepare_inputs("prompt", images, grids, defaultdict(float))

    def test_ordered_score_template_and_answer(self):
        question = {"type": "score", "criteria": ["bad", "good"]}
        prompts, images = render(self.model.tokenizer, "review", {"q": question}, self.model.labels)
        text, keys = prompts["q"]
        self.assertEqual(images, [])
        self.assertTrue(text.endswith("A. 0: bad\nB. 1: good\nassistant\nAnswer:"))
        self.assertEqual(answer(question, keys, [-2.0, -2.0])["score"], 0.5)
