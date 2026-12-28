"""CPU checks for KnowLine requests, label scoring, chunk boundaries and image positions."""

import json
from collections import defaultdict
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import ANY, MagicMock, patch

import torch

from tiiny_example.jev.knowline_qwen3_5 import demo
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
        self.model.tokenizer.encode.return_value = [1, 2, 3]
        self.model.tokenizer.apply_chat_template.side_effect = lambda turns, **kw: (
            "\n".join(t["content"] for t in turns) + "\nassistant\n"
        )
        self.model.temperatures = {}
        self.model.labels = ["A", "B"]
        self.model.label_ids = [5, 2]
        self.model.prefill = MagicMock(kernel_seconds=0.001)
        self.logits = torch.zeros(1, 1, 8)
        self.model.prefill.run_named.return_value = {"logits": self.logits}

    def test_chunked_decisions_reset_once_per_question(self):
        self.model.tokenizer.encode.return_value = [0, 1, 2, 3, 4]
        self.logits[..., 0] = 20  # Outside the candidate set.
        self.logits[..., 5] = 1
        self.model.prefill.run_named.side_effect = [{}, {"logits": self.logits}] * 2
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
        self.logits[..., 5] = -1
        questions = {"s": {"type": "score", "criteria": ["bad", "good"]}, "q": {"type": "noul"}}
        with TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "temperatures.json"
            for temperature, expected in ((None, 0.731059), (0.6494, 0.823448)):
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
        time, height, width = positions[:, 0].tolist()
        self.assertEqual(time, [0, 1, 1, 1, 1, 3, 4, 5])
        self.assertEqual(height, [0, 1, 1, 2, 2, 3, 4, 5])
        self.assertEqual(width, [0, 1, 2, 1, 2, 3, 4, 5])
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
        request = {
            "state": [{"role": "system", "content": "Policy"}, {"role": "user", "content": "My order"}],
            "questions": {"q": {"type": "noul", "instructions": "Refund?"}},
        }
        result, _ = self.model.decide(request, read_twice=True)
        prompt = self.model.tokenizer.encode.call_args.args[0]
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
        questions = {"a": {"type": "noul", "instructions": "First?"}, "b": {"type": "noul", "instructions": "Second?"}}
        args = tokenizer, "state", questions, self.model.labels
        single, _ = render(*args)
        tokenizer.encode.assert_not_called()
        # 2800 shared tokens plus 100 per question. One more token disables repetition.
        tokenizer.encode.side_effect = [range(2800), range(2900), range(2900)]
        prompts, _ = render(*args, read_twice=True)
        for qid, question in questions.items():
            text, keys = prompts[qid]
            self.assertEqual(text.count(question["instructions"]), 2)
            self.assertEqual(keys, single[qid][1])
        tokenizer.encode.side_effect = [range(2800), range(2900), range(2901)]
        self.assertEqual(render(*args, read_twice=True)[0], single)

    def test_read_twice_skips_images(self):
        tokenizer = self.model.tokenizer
        tokenizer.apply_chat_template.side_effect = lambda turns, **kw: "<|image_pad|>" + turns[-1]["content"]
        state = [{"role": "user", "content": [{"type": "image", "image": "photo.jpg"}]}]
        args = tokenizer, state, {"q": {"type": "noul"}}, self.model.labels
        self.assertEqual(render(*args, read_twice=True), render(*args))
        tokenizer.encode.assert_not_called()

    def test_demo_required_arguments_and_removed_flags(self):
        required = ["--model-dir", "pkg", "--request", "-"]
        with patch.object(demo, "_read_request") as read, redirect_stderr(StringIO()):
            for args in (required[:2], required[2:], [*required, "--image", "a.png"], [*required, "--no-read-twice"]):
                with self.subTest(args=args), patch("sys.argv", ["demo", *args]):
                    with self.assertRaises(SystemExit) as error:
                        demo.main()
                    self.assertEqual(error.exception.code, 2)
            read.assert_not_called()

    def _run_demo(self, source, *args, stdin=""):
        with (
            patch("sys.argv", ["demo", "--model-dir", "pkg", "--request", str(source), *args]),
            patch("sys.stdin", StringIO(stdin)),
            patch.object(demo, "setup_logging"),
            patch.object(demo, "KnowLineModel") as model,
            redirect_stdout(StringIO()) as output,
        ):
            model.return_value.__enter__.return_value = self.model
            demo.main()
            return output.getvalue()

    def test_demo_read_twice_is_opt_in(self):
        request = '{"state": "My order", "questions": {"refund": {"type": "noul"}}}'
        result = {"answers": {"refund": {"noul": 0.9}}, "usage": {"input_tokens": 10}}
        self.model.decide = MagicMock(return_value=(result, defaultdict(float)))
        output = self._run_demo("-", "--log-level", "debug", stdin=request)
        self.assertFalse(self.model.decide.call_args.kwargs["read_twice"])
        self.assertEqual(json.loads(output), result)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "out" / "result.json"
            output = self._run_demo("-", "--read-twice", "--output", str(path), stdin=request)
            self.assertTrue(self.model.decide.call_args.kwargs["read_twice"])
            self.assertEqual(output, "")
            self.assertEqual(json.loads(path.read_text(encoding="utf-8")), result)

    def test_demo_image_paths(self):
        content = [{"type": "image", "image": name} for name in ("a.png", "b.png")]
        state = [{"role": "user", "content": content}]
        request = json.dumps({"state": state, "questions": {"match": {"type": "noul"}}})
        self.model.tokenizer.apply_chat_template.side_effect = lambda turns, **kw: (
            "<|image_pad|>" * 2 + turns[-1]["content"]
        )
        self.model.tokenizer.encode.return_value = [7, 1, 7]
        features = [torch.ones(1, 2).half(), torch.zeros(1, 2).half()]
        encode = self.model._encode_images = MagicMock(return_value=(features, torch.tensor([[1, 2, 2], [1, 2, 2]])))
        with TemporaryDirectory() as directory:
            source = Path(directory) / "query.json"
            source.write_text(request, encoding="utf-8")
            self._run_demo(source, stdin=request.replace("a.png", "other.png"))
            encode.assert_called_with([source.parent / "a.png", source.parent / "b.png"], ANY)
            self._run_demo("-", stdin=request)
            encode.assert_called_with([Path.cwd() / "a.png", Path.cwd() / "b.png"], ANY)
            self._run_demo(source, "--image-path", "b.png", "--image-path", "a.png")
            encode.assert_called_with([Path("b.png"), Path("a.png")], ANY)
            self.assertEqual(encode.call_count, 3)
            with redirect_stderr(StringIO()) as errors, self.assertRaises(SystemExit) as error:
                self._run_demo(source, "--image-path", "a.png")
            self.assertEqual(error.exception.code, 2)
            self.assertIn("Expected 2 images, got 1", errors.getvalue())
