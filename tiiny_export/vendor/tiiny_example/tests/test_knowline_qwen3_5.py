"""CPU checks for KnowLine label scoring, chunk boundaries and image positions."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import MagicMock

import torch

from tiiny_example.jev.knowline_qwen3_5.decision import answer, render
from tiiny_example.jev.knowline_qwen3_5.model import KnowLineModel, _load_temperatures


class KnowLineTests(TestCase):
    def setUp(self):
        self.model = KnowLineModel.__new__(KnowLineModel)
        self.model.config = {"image_token_id": 7, "spatial_merge_size": 2}
        self.model.context_length = 16
        self.model.prefill_length = 4
        self.model.embedding_weight = torch.arange(16).reshape(8, 2).half()
        self.model.tokenizer = MagicMock()
        self.model.temperatures = {}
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

    def test_score_temperature_from_package(self):
        self.model.tokenizer.encode.return_value = [1, 2]
        logits = torch.zeros(1, 1, 8)
        logits[..., 5] = -1
        self.model.prefill.run_named.return_value = {"logits": logits}
        questions = {"s": {"type": "score", "criteria": ["bad", "good"]}, "q": {"type": "noul"}}
        with TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "temperatures.json"
            for temperature, expected in ((None, 0.731059), (0.6494, 0.823448), (0.7576, 0.789175), (0.6135, 0.836169)):
                with self.subTest(temperature=temperature):
                    if temperature is not None:
                        path.write_text(json.dumps({"score": temperature}), encoding="utf-8")
                    self.model.temperatures = _load_temperatures(root)
                    result, _ = self.model.decide({"state": "review", "questions": questions})
                    self.assertAlmostEqual(result["answers"]["s"]["score"], expected, places=6)
                    self.assertAlmostEqual(result["answers"]["q"]["noul"], 0.26894142)
            path.write_text('{"score": 0}', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "temperature"):
                _load_temperatures(root)

    def test_image_order_and_positions(self):
        self.model.tokenizer.encode.return_value = [1, 7, 2, 7, 3]
        images = [torch.full((4, 2), 23.0).half(), torch.full((1, 2), 42.0).half()]
        grids = torch.tensor([[1, 4, 4], [1, 2, 2]])
        hidden, positions = self.model._prepare_inputs("prompt", images, grids)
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
            self.model._prepare_inputs("prompt", images, grids)

    def test_ordered_score_template_and_answer(self):
        question = {"type": "score", "criteria": ["bad", "good"]}
        prompts, images = render(self.model.tokenizer, "review", {"q": question}, self.model.labels)
        text, keys = prompts["q"]
        self.assertEqual(images, [])
        self.assertTrue(text.endswith("A. 0: bad\nB. 1: good\nassistant\nAnswer:"))
        self.assertEqual(answer(question, keys, [-2.0, -2.0])["score"], 0.5)

    def test_read_twice_scores_one_prompt_with_one_system_turn(self):
        tokenizer = self.model.tokenizer
        tokenizer.apply_chat_template.side_effect = lambda turns, **kw: "\n".join(t["content"] for t in turns)
        tokenizer.encode.return_value = [1, 2, 3]
        self.model.prefill.run_named.return_value = {"logits": torch.zeros(1, 1, 8)}
        request = {
            "state": [{"role": "system", "content": "Policy"}, {"role": "user", "content": "My order"}],
            "questions": {"q": {"type": "noul", "instructions": "Refund?"}},
        }
        result, _ = self.model.decide(request, read_twice=True)
        prompt = tokenizer.encode.call_args.args[0]
        self.assertEqual(prompt.count("Policy"), 1)
        self.assertEqual(prompt.count("My order"), 2)
        self.assertEqual(prompt.count("Question: Refund?"), 2)
        self.assertIn("Read the same input again before answering:\nMy order", prompt)
        self.assertEqual(prompt.count("Answer:"), 1)
        self.assertEqual(result["usage"]["output_tokens"], 1)
        self.model.prefill.reset_caches.assert_called_once()
        self.model.prefill.run_named.assert_called_once()

    def test_read_twice_limit_counts_shared_prefix_once(self):
        tokenizer = self.model.tokenizer
        tokenizer.apply_chat_template.side_effect = lambda turns, **kw: "\n".join(t["content"] for t in turns)
        questions = {"a": {"type": "noul", "instructions": "First?"}, "b": {"type": "noul", "instructions": "Second?"}}
        single, _ = render(tokenizer, "state", questions, self.model.labels)
        tokenizer.encode.assert_not_called()
        for length in (3000, 3001):
            # 2800 shared tokens, then 100 tokens for the first question and 100 or 101 for the second.
            tokenizer.encode.side_effect = [range(2800), range(2900), range(length - 100)]
            prompts, _ = render(tokenizer, "state", questions, self.model.labels, read_twice=True)
            if length == 3000:
                for qid, (text, keys) in prompts.items():
                    self.assertEqual(text.count(questions[qid]["instructions"]), 2)
                    self.assertEqual(keys, single[qid][1])
            else:
                self.assertEqual(prompts, single)

    def test_read_twice_skips_images(self):
        tokenizer = self.model.tokenizer
        tokenizer.apply_chat_template.side_effect = lambda turns, **kw: "<|image_pad|>" + turns[-1]["content"]
        state = [{"role": "user", "content": [{"type": "image", "image": "photo.jpg"}]}]
        args = tokenizer, state, {"q": {"type": "noul"}}, self.model.labels
        self.assertEqual(render(*args, read_twice=True), render(*args))
        tokenizer.encode.assert_not_called()
