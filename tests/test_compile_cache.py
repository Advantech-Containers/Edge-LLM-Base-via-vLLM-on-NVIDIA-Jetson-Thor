"""The torch.compile cache survives a restart of the container.

Container Design Bug 63533: `docker-compose.yml` mounted the cache volume at
`/root/.cache/vllm`, but the image runs as `wise-edge` (uid 1000), which cannot
enter `/root`. vLLM wrote its cache to `~/.cache/vllm` in the container layer
instead, so every start after `./build.sh --stop` compiled the graph again.

The cache is a host folder that `build.sh` creates as the host user, bound
outside `~/.cache`: Docker creates every missing parent of a mount point as
root, and a root-owned `~/.cache` would lock the server out of the other
caches it keeps there. `VLLM_CACHE_ROOT` points vLLM at it.

Static checks only: they read the bundle's files and need the standard
library alone. Run with `python3 -m unittest discover -s tests` or pytest.
"""

from __future__ import annotations

import re
import unittest
from pathlib import Path

BUNDLE = Path(__file__).resolve().parent.parent
COMPOSE = BUNDLE / "docker-compose.yml"
BUILD = BUNDLE / "build.sh"
DOCS = (BUNDLE / "README.md", BUNDLE / "TROUBLESHOOTING.md")

SERVER_HOME = "/home/wise-edge"


def _cache_root() -> str:
    found = re.findall(r"^\s*-\s*VLLM_CACHE_ROOT=(\S+)\s*$", COMPOSE.read_text(encoding="utf-8"), re.M)
    if len(found) != 1:
        raise AssertionError(f"docker-compose.yml must set VLLM_CACHE_ROOT once, found {found}")
    return found[0]


class TestCompileCacheIsKept(unittest.TestCase):
    def test_nothing_is_mounted_under_root(self):
        mounts = re.findall(r":(/root/\S*?)(?::r[ow])?\s*$", COMPOSE.read_text(encoding="utf-8"), re.M)
        self.assertEqual(mounts, [], "the server runs as wise-edge and cannot use a mount under /root")

    def test_the_cache_root_is_a_host_folder_bound_outside_dot_cache(self):
        root = _cache_root()
        self.assertFalse(root.startswith(f"{SERVER_HOME}/.cache"),
                         f"{root}: Docker would create {SERVER_HOME}/.cache as root")
        binds = re.findall(rf"^\s*-\s*\$\{{(\w+):-[^}}]+\}}:{re.escape(root)}:rw\s*$",
                           COMPOSE.read_text(encoding="utf-8"), re.M)
        self.assertEqual(len(binds), 1, f"one host folder must be bound read-write at {root}")
        self.assertRegex(BUILD.read_text(encoding="utf-8"), rf"mkdir -p [^\n]*\"\$\{{{binds[0]}\}}\"",
                         f"build.sh must create ${{{binds[0]}}} as the host user before the bind")

    def test_no_named_volume_is_left_behind(self):
        self.assertNotIn("vllm-compile-cache", COMPOSE.read_text(encoding="utf-8"))

    def test_the_documents_name_the_cache_the_bundle_uses(self):
        for doc in DOCS:
            self.assertNotIn("/root/.cache", doc.read_text(encoding="utf-8"), doc.name)


if __name__ == "__main__":
    unittest.main()
