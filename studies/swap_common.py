"""Helpers shared by the two tokenizer-swap wrappers."""
from __future__ import annotations

import os
import os.path as osp
import subprocess

from models import PACKAGE_ROOT


def resolve_entry(repo, entry):
    """Absolute path to an official entry point, with a clear error if the repository is missing."""
    path = osp.join(repo, entry)
    if not osp.exists(path):
        raise FileNotFoundError(
            f"official entry point not found: {path}\nClone the official repository to "
            f"{repo} (see THIRD_PARTY.md) and point --reference-root at its parent directory.")
    return path


def run_official(cmd, repo, print_only=False):
    """Run ``cmd`` inside an official repository, with this package importable."""
    print(f"[swap] cwd {repo}\n$ " + " ".join(cmd), flush=True)
    if not print_only:
        path = os.pathsep.join(filter(None, [PACKAGE_ROOT, os.environ.get("PYTHONPATH")]))
        subprocess.run(cmd, cwd=repo, check=True, env={**os.environ, "PYTHONPATH": path})
