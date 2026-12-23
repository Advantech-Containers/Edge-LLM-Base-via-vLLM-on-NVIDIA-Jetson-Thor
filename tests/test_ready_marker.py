"""The ready marker is one path, writable by the image's non-root user.

Container Design Bug 61441: the release image
(`harbor.edgesync.cloud/weda-release/weda-llm-base`) runs as the non-root
user `wise-edge`. The marker `/wise-edge/weda-llm-base/.ready` lived in a
directory the image does not have: Docker creates it as root for the compose
mounts under it, so the entrypoint and scripts/serve.py could not write the
marker, and `./build.sh` waited for it until its 1200 s timeout although
/health answered 200.

The marker now lives in /tmp, which every user of the image can write, and
the entrypoint, the model-server supervisor, the launcher and the
troubleshooting guide name the same path.

Static checks only: they read the bundle's files and need the standard
library alone. Run with `python3 -m unittest discover -s tests` or pytest.
"""

from __future__ import annotations

import posixpath
import re
import unittest
from pathlib import Path

BUNDLE = Path(__file__).resolve().parent.parent
WRITERS = (BUNDLE / "entrypoint.sh", BUNDLE / "scripts" / "serve.py")
READER = BUNDLE / "build.sh"
GUIDE = BUNDLE / "TROUBLESHOOTING.md"

MARKER = re.compile(r"/[\w./-]*\.ready\b")
WRITABLE_BY_ANY_USER = "/tmp"


def _markers(path: Path) -> set[str]:
    return set(MARKER.findall(path.read_text(encoding="utf-8")))


class TestReadyMarker(unittest.TestCase):
    def test_writers_launcher_and_guide_name_one_marker(self):
        found = {path.name: _markers(path) for path in (*WRITERS, READER, GUIDE)}
        for name, markers in found.items():
            self.assertTrue(markers, f"{name} names no ready marker")
        self.assertEqual(
            len(set().union(*found.values())), 1,
            f"the ready marker must be one path in every file, found {found}",
        )

    def test_marker_is_in_a_directory_the_non_root_user_can_write(self):
        for path in (*WRITERS, READER):
            for marker in _markers(path):
                self.assertEqual(
                    posixpath.dirname(marker), WRITABLE_BY_ANY_USER,
                    f"{path.name} uses {marker}: the image's non-root user cannot "
                    f"create it; use a file in {WRITABLE_BY_ANY_USER}",
                )


if __name__ == "__main__":
    unittest.main()
