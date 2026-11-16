"""Smoke tests for the package itself."""

import subprocess
import sys
from pathlib import Path

import lbt


def test_package_version() -> None:
    assert lbt.__version__ == "0.1.0"


def test_jobs_module_imports_without_api_cycle() -> None:
    """A direct import must not pull in the FastAPI app and re-enter lbt.jobs."""
    project_root = Path(__file__).resolve().parent.parent
    result = subprocess.run(
        [sys.executable, "-c", "import lbt.jobs"],
        cwd=project_root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
