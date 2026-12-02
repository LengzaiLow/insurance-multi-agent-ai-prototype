"""Run Git-dependent tests only inside a Git checkout that tracks this project.

Some tests ask Git about this project: which files it tracks, their ``eol`` attributes, and what it
ignores. Git cannot answer that for:

* a source archive (for example GitHub's "Download ZIP", or any extracted copy), which has no Git
  metadata at all, even on a machine where Git is installed;
* a copy that sits inside some *unrelated* Git repository, whose index, attributes and ignore rules
  say nothing about this project. Asking it anyway would test the wrong repository.

So these tests run only when Git is installed, ``PROJECT_ROOT`` is inside a Git working tree, and that
working tree tracks this project's own files. Otherwise they are skipped with the reason. Checks that
need no Git (for example, LF line endings in the files as they are on disk) always run.
"""

from __future__ import annotations

import functools
import shutil
import subprocess

import pytest

from ops_lab.config import PROJECT_ROOT

# Files every checkout of this project tracks. An unrelated enclosing repository tracks none of them.
PROJECT_MARKERS = ("pyproject.toml", ".gitattributes", "src/ops_lab/__init__.py")


@functools.cache
def checkout_problem() -> str | None:
    """Why Git cannot answer questions about this project here, or ``None`` if it can."""
    if shutil.which("git") is None:
        return "git is not installed"
    try:
        inside = subprocess.run(["git", "rev-parse", "--is-inside-work-tree"], cwd=PROJECT_ROOT,
                                capture_output=True, text=True, timeout=60)
        if inside.returncode != 0 or inside.stdout.strip() != "true":
            return "not inside a usable Git checkout (for example, an extracted source archive)"
        tracked = subprocess.run(["git", "ls-files", "--error-unmatch", "--", *PROJECT_MARKERS], cwd=PROJECT_ROOT,
                                 capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return "git could not be run"
    if tracked.returncode != 0:
        return "the enclosing Git repository does not track this project (an unrelated parent repository)"
    return None


requires_git_checkout = pytest.mark.skipif(checkout_problem() is not None,
                                           reason=checkout_problem() or "inside a Git checkout of this project")
