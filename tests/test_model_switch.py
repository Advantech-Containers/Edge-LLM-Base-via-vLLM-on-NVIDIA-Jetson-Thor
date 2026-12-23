"""The start-up log and the README tell the truth about which model is served.

Container Design Issue 63677: `entrypoint.sh` tested the image's
`HUGGINGFACE_HUB_CACHE` (`/models/huggingface/hub`), a folder that
`scripts/download_models.py` never creates, so every start warned that vLLM
"will try to download" although the model was in the cache. With
`HF_HUB_OFFLINE=1` nothing is ever downloaded: a missing model fails the start.
`scripts/serve.py` now checks the active profile's model in the cache the
profile names, and says the start will fail when it is not there.

Container Design Issue 63676: vLLM serves only the `default_profile` model, so
a request naming another model returns 404. The README showed such a request
without saying how to switch the served model.

Run with `python3 -m unittest discover -s tests` or pytest; the serve.py tests
need PyYAML, as serve.py does.
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

BUNDLE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BUNDLE / "scripts"))


class StartupCacheMessage(unittest.TestCase):
    MODEL = "Qwen/Qwen3-0.6B"

    def check(self, cache):
        import serve
        return serve.missing_model_warning(self.MODEL, str(cache))

    def test_no_warning_when_model_is_in_the_cache(self):
        with tempfile.TemporaryDirectory() as cache:
            (Path(cache) / "models--Qwen--Qwen3-0.6B" / "snapshots" / "abc").mkdir(parents=True)
            self.assertIsNone(self.check(cache))

    def test_missing_model_says_the_start_will_fail(self):
        with tempfile.TemporaryDirectory() as cache:
            message = self.check(cache)
        self.assertIn("will fail", message)
        self.assertIn("download_models.py", message)
        self.assertNotIn("will try to download", message)

    def test_missing_cache_dir_says_the_start_will_fail(self):
        with tempfile.TemporaryDirectory() as parent:
            self.assertIn("will fail", self.check(Path(parent) / "absent"))

    def test_entrypoint_no_longer_promises_a_download(self):
        self.assertNotIn("will try to download", (BUNDLE / "entrypoint.sh").read_text())


class ReadmeModelSwitch(unittest.TestCase):
    def test_switch_steps_come_before_a_request_for_another_model(self):
        readme = (BUNDLE / "README.md").read_text()
        query = readme[readme.index("### 3. Query the Model"):]
        before_gemma = query[:query.index('"model": "gemma4-26b-a4b-nvfp4"')]
        for step in ("./build.sh --stop", "default_profile:", "download_models.py --profile"):
            self.assertIn(step, before_gemma)


if __name__ == "__main__":
    unittest.main()
