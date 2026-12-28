"""CPU checks for the D3 decision readout, whole-prompt prefill and image positions."""

import json
from contextlib import chdir, redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import MagicMock, patch

import torch
from PIL import Image

from tiiny_example.jev.d3 import demo
from tiiny_example.jev.d3.decision import MAX_OPTIONS, answer, normalize_question, render
from tiiny_example.jev.d3.model import D3Model


class D3Tests(TestCase):
    def setUp(self):
        self.model = D3Model.__new__(D3Model)
        self.model.config = {"model_name": "d3", "image_token_id": 7, "spatial_merge_size": 2}
        self.model.context_length = self.model.prefill_length = 6
        self.model.embedding_weight = torch.arange(16).reshape(8, 2).half()
        self.model.tokenizer = MagicMock()
        self.model.tokenizer.apply_chat_template.side_effect = lambda turns, **kw: turns[-1]["content"]
        self.model.temperature = 2.0
        self.model.codes = ["A", "B", "C"]
        self.model.prefill = MagicMock(kernel_seconds=0.001)
        logits = torch.zeros(1, 1, MAX_OPTIONS)
        logits[..., 1] = 2
        logits[..., -1] = 100  # Inactive answer code.
        self.model.prefill.run_named.return_value = {"logits": logits}

    def test_prefill_and_readout(self):
        self.model.tokenizer.encode.return_value = [1, 2, 3, 4, 5]
        questions = {
            "refund": {"type": "noul", "instructions": "Should we offer a refund?"},
            "tone": {"type": "choice", "criteria": {"angry": None, "neutral": None, "happy": None}},
        }
        result, _ = self.model.decide(state="My order arrived broken.", questions=questions)
        self.assertEqual(result["usage"], {"input_tokens": 10, "output_tokens": 0})
        self.assertAlmostEqual(result["answers"]["refund"]["noul"], 0.73105858)
        self.assertEqual(result["answers"]["tone"]["choice"], "neutral")
        self.assertEqual(self.model.prefill.run_named.call_count, 2)
        for call in self.model.prefill.run_named.call_args_list:
            inputs = call.args[0]
            self.assertEqual(call.kwargs["outputs"], ("logits",))
            self.assertEqual(inputs["active_tokens"].tolist(), [5])
            self.assertEqual(inputs["linear_mask"].tolist(), [[1, 1, 1, 1, 1, 0]])
            self.assertEqual(inputs["time_position_ids"].tolist(), [0, 1, 2, 3, 4, 0])
            self.assertEqual(inputs["hidden"][:, -1].count_nonzero(), 0)

    def test_question_errors_do_not_truncate_or_skip_other_questions(self):
        self.model.tokenizer.encode.side_effect = [[1] * 7, [2] * 6]
        questions = {"bad": {"type": "score", "criteria": ["bad"]}, "long": {"type": "noul"}, "ok": {"type": "noul"}}
        result, _ = self.model.decide(state="", questions=questions)
        self.assertEqual(result["answers"]["bad"]["error"], "invalid_question")
        self.assertEqual(result["answers"]["long"]["error"], "max_length_exceeded")
        self.assertIn("noul", result["answers"]["ok"])
        self.model.prefill.run_named.assert_called_once()
        self.assertEqual(result["usage"]["input_tokens"], 6)

    def test_score_preserves_level_order(self):
        q = normalize_question({"type": "score", "criteria": ["low", "medium", "high"]})
        prompt = render(self.model.tokenizer, "Ticket", q, self.model.codes)
        self.assertIn("Options:\nA: low\nB: medium\nC: high\n\n", prompt)
        result = answer(q, [0.1, 0.3, 0.6])
        self.assertAlmostEqual(result["score"], 1.5)
        self.assertEqual(result["legend"], {"0": "low", "1": "medium", "2": "high"})

    def test_image_features_reused_for_all_questions(self):
        self.model.tokenizer.apply_chat_template.return_value = "<|image_pad|>"
        self.model.tokenizer.apply_chat_template.side_effect = None
        self.model.tokenizer.encode.return_value = [1, 7, 2]
        processor = MagicMock(merge_size=2)
        processor.get_number_of_image_patches.return_value = 16
        self.model._load_vision = MagicMock()
        self.model._load_vision.return_value.image_processor = processor
        features = torch.full((4, 2), 13, dtype=torch.float16)
        self.model._encode_images = MagicMock(return_value=([features], torch.tensor([[1, 4, 4]]), 0.1))
        questions = {name: {"type": "noul"} for name in ("red", "blue", "green")}
        with TemporaryDirectory() as directory:
            image = Path(directory).resolve() / "square.png"
            Image.new("RGB", (64, 64), "red").save(image)
            result, stats = self.model.decide(state="Check the color.", questions=questions, images=[image])
        self.model._encode_images.assert_called_once_with([image], [4])
        self.assertEqual(result["usage"]["input_tokens"], 18)
        self.assertEqual(stats["image_tokens"], 4)
        self.assertEqual(self.model.prefill.run_named.call_count, 3)
        inputs = self.model.prefill.run_named.call_args.args[0]
        self.assertTrue(torch.equal(inputs["hidden"][0, 1:5], features))
        self.assertEqual(inputs["time_position_ids"].tolist(), [0, 1, 1, 1, 1, 3])
        self.assertEqual(inputs["height_position_ids"].tolist(), [0, 1, 1, 2, 2, 3])
        self.assertEqual(inputs["width_position_ids"].tolist(), [0, 1, 2, 1, 2, 3])


class D3DemoTests(TestCase):
    def test_required_arguments_and_removed_flags(self):
        required = ["--model-dir", "pkg", "--request", "-"]
        for args in (required[:2], required[2:], [*required, "--image", "a.png"], [*required, "--profile"]):
            with (
                self.subTest(args=args),
                patch("sys.argv", ["demo", *args]),
                patch("sys.stdin", StringIO('{"state": "", "questions": {"q": {"type": "noul"}}}')),
                patch.object(demo, "D3Model") as model,
                redirect_stderr(StringIO()),
            ):
                with self.assertRaises(SystemExit) as error:
                    demo.main()
                self.assertEqual(error.exception.code, 2)
                model.assert_not_called()

    def test_request_sources_and_image_paths(self):
        request = {"state": "Check color", "questions": {"red": {"type": "noul"}}, "images": ["a.png"]}
        result = {"answers": {"red": {"noul": 0.9}}, "usage": {"input_tokens": 12, "output_tokens": 0}}
        stats = {"prefill_seconds": 0.2, "kernel_seconds": 0.1, "total_seconds": 0.3}
        with TemporaryDirectory() as directory, chdir(directory), patch.object(demo, "setup_logging"):
            source = Path("inputs/query.json")
            source.parent.mkdir()
            source.write_text(json.dumps(request), encoding="utf-8")
            for path in ("inputs/a.png", "a.png", "b.png"):
                Image.new("RGB", (32, 32)).save(path)
            destination = Path("results/answer.json")
            for filename, flags, expected in (
                (str(source), [], ["inputs/a.png"]),
                ("-", ["--output", str(destination), "--log-level", "debug"], ["a.png"]),
                (str(source), ["--image-path", "b.png", "--image-path", "a.png"], ["b.png", "a.png"]),
            ):
                with (
                    self.subTest(filename=filename, flags=flags),
                    patch("sys.argv", ["demo", "--model-dir", "pkg", "--request", filename, *flags]),
                    patch("sys.stdin", StringIO(json.dumps(request))),
                    patch.object(demo, "D3Model") as model,
                    redirect_stdout(StringIO()) as output,
                ):
                    decide = model.return_value.__enter__.return_value.decide
                    decide.return_value = result, stats
                    demo.main()
                    if "--output" in flags:
                        self.assertEqual(output.getvalue(), "")
                        self.assertEqual(json.loads(destination.read_text(encoding="utf-8")), result)
                    else:
                        self.assertEqual(json.loads(output.getvalue()), result)
                    decide.assert_called_once()
                    kwargs = decide.call_args.kwargs
                    self.assertEqual(kwargs["state"], request["state"])
                    self.assertEqual(kwargs["questions"], request["questions"])
                    paths = [Path(path).resolve() for path in kwargs["images"]]
                    self.assertEqual(paths, [Path(path).resolve() for path in expected])
