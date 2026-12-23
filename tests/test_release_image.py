"""The Thor bundle pulls the released weda-llm-base image.

Container Design Bug 61441: `.env` and TROUBLESHOOTING.md named the August
2026 Azure Container Registry build
(`edgesync.azurecr.io/advantech/cognitive-rag-llm-via-vllm-on-nvidia-jetson-thor`)
instead of the image the release pipeline publishes to Harbor `weda-release`.

The image is pinned by its release tag (`<version>-thor`). Since 1.1.0 the
pipeline publishes that tag once, after the hardware tests, and never replaces
it. Older versions are refused: the plain `1.0.0-thor` tag has been carried by
several builds, and 1.0.0 has vLLM 0.20, which cannot load the bundle's
vLLM 0.35 profiles (Task 62277).

Static checks only: they read the bundle's files and need the standard
library alone. Run with `python3 -m unittest discover -s tests` or pytest.
"""

from __future__ import annotations

import re
import unittest
from pathlib import Path

BUNDLE = Path(__file__).resolve().parent.parent
ENV = BUNDLE / ".env"
TROUBLESHOOTING = BUNDLE / "TROUBLESHOOTING.md"

RELEASE_REPOSITORY = "harbor.edgesync.cloud/weda-release/weda-llm-base"
RELEASE_THOR_TAG = re.compile(r"(\d+)\.(\d+)\.(\d+)-thor")
OLDEST_VERSION = (1, 1, 0)

# Registries a customer of the release bundle must not be sent to.
NON_RELEASE_REGISTRIES = ("azurecr.io", "harbor.edgesync.cloud/weda-ai/")


def _assignments(text: str, name: str) -> list[str]:
    """Values of the uncommented `name=value` lines of text."""
    pattern = re.compile(rf"^\s*{re.escape(name)}=(\S+)\s*$")
    return [m.group(1) for line in text.splitlines() if (m := pattern.match(line))]


def _assert_release_image(case: unittest.TestCase, image: str, where: str) -> None:
    repository, _, tag = image.partition(":")
    case.assertEqual(
        repository, RELEASE_REPOSITORY,
        f"{where} must pull from {RELEASE_REPOSITORY}, not {image}",
    )
    match = RELEASE_THOR_TAG.fullmatch(tag)
    case.assertIsNotNone(match, f"{where} must pin a <version>-thor release tag, not '{tag}'")
    case.assertGreaterEqual(
        tuple(map(int, match.groups())), OLDEST_VERSION,
        f"{where} must pin 1.1.0-thor or later, not '{tag}'",
    )


class TestEnvPullsTheReleaseImage(unittest.TestCase):
    def test_llm_image_is_set_once_to_the_release_image(self):
        images = _assignments(ENV.read_text(encoding="utf-8"), "LLM_IMAGE")
        self.assertEqual(len(images), 1, f".env must set LLM_IMAGE once, found {images}")
        _assert_release_image(self, images[0], ".env LLM_IMAGE")

    def test_no_line_names_a_non_release_registry(self):
        for number, line in enumerate(ENV.read_text(encoding="utf-8").splitlines(), 1):
            for registry in NON_RELEASE_REGISTRIES:
                self.assertNotIn(registry, line, f".env line {number} names {registry}: {line}")


class TestTroubleshootingRestoresTheReleaseImage(unittest.TestCase):
    def test_every_llm_image_fix_names_the_image_env_ships(self):
        shipped = _assignments(ENV.read_text(encoding="utf-8"), "LLM_IMAGE")
        fixes = _assignments(TROUBLESHOOTING.read_text(encoding="utf-8"), "LLM_IMAGE")
        self.assertTrue(fixes, "TROUBLESHOOTING.md must show the LLM_IMAGE line to restore")
        for image in fixes:
            _assert_release_image(self, image, "TROUBLESHOOTING.md LLM_IMAGE")
            self.assertEqual([image], shipped, "TROUBLESHOOTING.md must restore the image .env ships")


if __name__ == "__main__":
    unittest.main()
