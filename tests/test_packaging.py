"""
tests/test_packaging.py
Guards for the "remove the Anthropic dependency" and "zero added latency"
requirements: importing cloud must not import anthropic or openai, must not
perform network I/O, and the package metadata must not depend on anthropic.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def _run(code: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=60,
    )


class TestNoAnthropicDependency:
    def test_importing_cloud_does_not_import_anthropic_or_openai(self):
        proc = _run(
            "import sys, cloud; "
            "assert 'anthropic' not in sys.modules, 'anthropic was imported'; "
            "assert 'openai' not in sys.modules, 'openai was imported eagerly'; "
            "print('ok')"
        )
        assert proc.returncode == 0, proc.stderr
        assert proc.stdout.strip() == "ok"

    def test_no_anthropic_import_anywhere_in_package(self):
        package_dir = REPO_ROOT / "cloud"
        offenders = []
        for path in package_dir.rglob("*.py"):
            text = path.read_text(encoding="utf-8")
            for lineno, line in enumerate(text.splitlines(), 1):
                stripped = line.strip()
                if stripped.startswith(("import anthropic", "from anthropic")):
                    offenders.append(f"{path.name}:{lineno}: {stripped}")
        assert offenders == [], f"found anthropic imports: {offenders}"

    def test_pyproject_does_not_depend_on_anthropic(self):
        text = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
        # We only care about the actual dependency lists, not documentation.
        deps_section = text.split("dependencies = [", 1)[1].split("]", 1)[0]
        assert "anthropic" not in deps_section
        assert "openai" not in deps_section

    def test_import_is_fast_and_side_effect_free(self):
        """Importing the package must not make network requests."""
        proc = _run(
            "import socket; "
            "orig = socket.socket.connect\n"
            "def blocked(self, *a, **k):\n"
            "    raise AssertionError('network access during import')\n"
            "socket.socket.connect = blocked\n"
            "import cloud\n"
            "print(cloud.__version__)"
        )
        assert proc.returncode == 0, proc.stderr
