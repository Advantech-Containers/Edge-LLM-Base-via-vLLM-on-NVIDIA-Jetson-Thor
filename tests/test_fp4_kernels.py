"""The README describes the NVFP4 kernels vLLM 0.35 runs, and shows an image request.

Container Design Issue 63535:
1. The README said every NVFP4 checkpoint runs on the CUTLASS FP4 path. On
   vLLM 0.35 only the dense Qwen3.8 does; for the MoE profiles vLLM picks the
   Marlin weight-only FP4 kernel. The bundle still exported two variables
   vLLM 0.35 does not know (it warns "Unknown vLLM environment variable").
2. The README said three models answer questions about images but showed
   only text requests.

Static checks only: they read the bundle's files and need the standard
library alone. Run with `python3 -m unittest discover -s tests` or pytest.
"""

from __future__ import annotations

import unittest
from pathlib import Path

BUNDLE = Path(__file__).resolve().parent.parent
README = BUNDLE / "README.md"

# Variables vLLM 0.35.0 does not read; the bundle requires a 1.1.0 image (vLLM 0.35).
UNKNOWN_TO_VLLM = ("VLLM_NVFP4_GEMM_BACKEND", "VLLM_USE_FLASHINFER_MOE_FP4", "VLLM_COMPILER_CACHE_DIR")
# Files that configure or document the running bundle (benchmark reports are history).
LIVE_FILES = ("docker-compose.yml", "entrypoint.sh", "build.sh", "README.md", "TROUBLESHOOTING.md",
              "scripts/serve.py", "config/loader.py", "config/llm_config.yaml")


class TestFp4Kernels(unittest.TestCase):
    def test_no_variable_unknown_to_vllm_is_set_or_documented(self):
        for name in LIVE_FILES:
            text = (BUNDLE / name).read_text(encoding="utf-8")
            for var in UNKNOWN_TO_VLLM:
                self.assertNotIn(var, text, f"{name} still names {var}")
            self.assertNotIn("nvfp4_gemm_backend", text, name)
            self.assertNotIn("use_flashinfer_moe_fp4", text, name)

    def test_the_readme_names_the_kernel_of_each_kind_of_profile(self):
        text = README.read_text(encoding="utf-8")
        self.assertNotIn("in-wheel CUTLASS FP4", text, "only the dense Qwen3.8 runs on CUTLASS FP4")
        self.assertIn("Marlin", text, "the MoE NVFP4 profiles run on the Marlin weight-only FP4 kernel")


class TestImageRequest(unittest.TestCase):
    def test_the_query_section_shows_an_image_request(self):
        text = README.read_text(encoding="utf-8")
        start = text.index("### 3. Query the Model")
        section = text[start:text.index("### 4.", start)]
        self.assertIn('"type": "image_url"', section)
        self.assertIn("data:image/", section)


if __name__ == "__main__":
    unittest.main()
