"""The shipped models are selectable, documented, downloadable and start in time.

Container Design Task 62277 moved the Thor image to vLLM 0.35.0, which loads
two NVFP4 checkpoints that 0.20.0 refuses (`KeyError: ...experts.w2_*_scale`).
The same version times every FlashInfer GEMM kernel at start unless told not
to: an FP8 model was still not ready after 60 minutes on Thor.

Container Design Bug 61510: the downloader fetched every file of a model
repository, 196 GB instead of 65 GB for gpt-oss-120b.

Static checks plus the launcher's own helper; needs PyYAML, like the launcher.
Run with `python3 -m unittest discover -s tests` or pytest.
"""

from __future__ import annotations

import importlib.util
import os
import re
import sys
import types
import unittest
from fnmatch import fnmatch
from pathlib import Path
from unittest import mock

BUNDLE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BUNDLE))

import yaml  # noqa: E402

from config.loader import load_llm_config  # noqa: E402

SHIPPED = {
    "qwen3-0.6b-sanity": "Qwen/Qwen3-0.6B",
    "nemotron3.5-lightning-30b-a3b-nvfp4": "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4",
    "qwen3.6-35b-a3b-nvfp4": "nvidia/Qwen3.6-35B-A3B-NVFP4",
    "qwen3.8-27b-nvfp4": "nvidia/Qwen3.8-27B-NVFP4",
    "gemma4-26b-a4b-nvfp4": "nvidia/Gemma-4-26B-A4B-NVFP4",
    "gpt-oss-120b-mxfp4": "openai/gpt-oss-120b",
}
# The vLLM parser that takes a model's thinking out of the answer; the other models need none.
REASONING_PARSER = {
    "qwen3-0.6b-sanity": "qwen3",
    "nemotron3.5-lightning-30b-a3b-nvfp4": "nemotron_v3",
    "qwen3.6-35b-a3b-nvfp4": "qwen3",
    "qwen3.8-27b-nvfp4": "qwen3",
}
NEEDS_VLLM_035 = ("nemotron3.5-lightning-30b-a3b-nvfp4", "qwen3.6-35b-a3b-nvfp4")


def _load_script(name):
    spec = importlib.util.spec_from_file_location(f"weda_{name}", BUNDLE / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _readme_rows(heading):
    """Table rows of the README section whose heading contains `heading`."""
    text = (BUNDLE / "README.md").read_text(encoding="utf-8")
    section = next(part for part in text.split("\n## ") if heading in part.splitlines()[0])
    return [line for line in section.splitlines() if line.startswith("|")]


class TestShippedModels(unittest.TestCase):
    def test_the_configuration_ships_exactly_the_agreed_models(self):
        profiles = yaml.safe_load((BUNDLE / "config" / "llm_config.yaml").read_text(encoding="utf-8"))["profiles"]
        self.assertEqual({name: p["model"] for name, p in profiles.items()}, SHIPPED)

    def test_each_profile_loads_and_is_served_under_its_own_name(self):
        for name in SHIPPED:
            with self.subTest(profile=name):
                self.assertEqual(load_llm_config(name).served_model_name, name)

    def test_the_default_is_the_small_model_and_the_readme_queries_it(self):
        default = load_llm_config().served_model_name
        self.assertEqual(default, "qwen3-0.6b-sanity")
        self.assertIn(f'"model": "{default}"', (BUNDLE / "README.md").read_text(encoding="utf-8"))

    def test_the_readme_lists_every_shipped_profile(self):
        rows = _readme_rows("Embedded AI Models")
        for name in SHIPPED:
            with self.subTest(profile=name):
                self.assertEqual(len([row for row in rows if f"`{name}`" in row]), 1)

    def test_the_readme_gives_speeds_only_for_shipped_profiles(self):
        named = [row.split("`")[1] for row in _readme_rows("Performance") if "`" in row]
        self.assertTrue(named)
        self.assertLessEqual(set(named), set(SHIPPED))


class TestThinkingModels(unittest.TestCase):
    """Without a parser the reply starts with the model's thinking (seen on Thor, 2026-12-19)."""

    def test_the_thinking_is_kept_out_of_the_answer(self):
        for name in SHIPPED:
            with self.subTest(profile=name):
                found = [a for a in load_llm_config(name).extra_serve_args if a.startswith("--reasoning-parser")]
                parser = REASONING_PARSER.get(name)
                self.assertEqual(found, [f"--reasoning-parser={parser}"] if parser else [])

    def test_the_readme_requests_leave_room_for_the_answer(self):
        """At 128 tokens the default model was still thinking in 3 of 3 runs, so no answer came."""
        limits = re.findall(r'"max_tokens": (\d+)', (BUNDLE / "README.md").read_text(encoding="utf-8"))
        self.assertTrue(limits)
        for limit in limits:
            self.assertGreaterEqual(int(limit), 1024)


class TestWiseBench(unittest.TestCase):
    def test_the_bundle_runs_the_scorecard_of_the_image(self):
        """A copy in the bundle checks for packages that the image no longer has."""
        launcher = BUNDLE / "scripts" / "wise-bench"
        content = launcher.read_bytes()
        self.assertTrue(content.startswith(b"#!/bin/sh\n"), "scripts/wise-bench must be the launcher, not a program")
        self.assertIn(b"/opt/wise-bench/bin/wise-bench", content)
        self.assertTrue(os.access(launcher, os.X_OK))


class TestGpuInAShell(unittest.TestCase):
    def test_commands_in_the_running_container_reach_the_gpu(self):
        """/dev/nvmap belongs to the video group. The NVIDIA runtime gives it to the server only,
        so `docker exec` as the image's non-root user found no GPU (seen on Thor, 2026-12-19)."""
        compose = yaml.safe_load((BUNDLE / "docker-compose.yml").read_text(encoding="utf-8"))
        self.assertIn("video", compose["services"]["weda-llm-base"].get("group_add", []))


class TestModelsThatNeedVllm035(unittest.TestCase):
    def test_the_readme_names_the_version_each_needs(self):
        rows = _readme_rows("Embedded AI Models")
        for name in NEEDS_VLLM_035:
            with self.subTest(profile=name):
                self.assertIn("vLLM ≥ 0.35", next(row for row in rows if f"`{name}`" in row))

    def test_the_guide_explains_the_load_error_of_an_older_image(self):
        guide = (BUNDLE / "TROUBLESHOOTING.md").read_text(encoding="utf-8")
        self.assertIn("experts.w2_weight_scale", guide)


class TestFlashinferAutotune(unittest.TestCase):
    """The flag is needed from 0.35 on, and an older vLLM refuses it."""

    @classmethod
    def setUpClass(cls):
        cls.serve = _load_script("serve")

    def test_autotune_is_off_only_where_vllm_has_the_switch(self):
        off = ["--disable-flashinfer-autotune"]
        cases = (("0.20.0+cu130", []), ("0.34.9", []), ("0.35.0", off), ("0.35.0rc1", off), ("1.0.0", off))
        for found, expected in cases:
            with self.subTest(vllm=found), mock.patch.object(self.serve, "version", return_value=found):
                self.assertEqual(self.serve.autotune_args(), expected)

    def test_an_unknown_version_leaves_the_default(self):
        missing = self.serve.PackageNotFoundError("vllm")
        with mock.patch.object(self.serve, "version", side_effect=missing):
            self.assertEqual(self.serve.autotune_args(), [])


class TestDownloadScope(unittest.TestCase):
    def test_the_second_copies_of_the_weights_are_not_downloaded(self):
        """gpt-oss-120b keeps 65 GB each under original/ and metal/; vLLM reads the root files."""
        calls = []
        hub = types.ModuleType("huggingface_hub")
        hub.snapshot_download = lambda **kwargs: calls.append(kwargs)
        with mock.patch.dict(sys.modules, {"huggingface_hub": hub}):
            downloader = _load_script("download_models")
        with mock.patch.object(sys, "argv", ["download_models.py", "--profile", "gpt-oss-120b-mxfp4"]), \
                mock.patch.object(downloader.os, "makedirs"), mock.patch("builtins.print"):
            downloader.main()
        self.assertEqual([call["repo_id"] for call in calls], ["openai/gpt-oss-120b"])
        ignored = calls[0].get("ignore_patterns") or []
        skipped = lambda path: any(fnmatch(path, pattern) for pattern in ignored)
        self.assertTrue(skipped("original/model--00001-of-00007.safetensors"))
        self.assertTrue(skipped("metal/model.bin"))
        for needed in ("config.json", "tokenizer.json", "model-00001-of-00015.safetensors"):
            self.assertFalse(skipped(needed), needed)


if __name__ == "__main__":
    unittest.main()
