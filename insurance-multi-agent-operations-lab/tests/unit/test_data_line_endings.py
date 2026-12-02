"""Hash-pinned data files are stored and checked out with LF line endings on every platform.

The knowledge corpus hash, the proposal hashes and the evaluation manifest and references are
SHA-256 of exact file bytes. A checkout that converted these files to CRLF (Git for Windows
defaults to core.autocrlf=true) would change every hash, so ``.gitattributes`` pins them to LF.

The files on disk are checked everywhere, including an extracted source archive. The Git checks
(tracked files, ``eol`` attributes, the index) run only inside a Git checkout of this project:
see ``tests/git_checkout.py``.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from fakes import load_knowledge
from git_checkout import requires_git_checkout

from ops_lab.config import PROJECT_ROOT

HASHED = ("data/knowledge", "data/proposals", "data/evaluation")
# The public repository publishes 30 such files; the six held-out evaluation files are not published.
MIN_PINNED_FILES = 30


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=PROJECT_ROOT, capture_output=True, text=True, check=True).stdout


def tracked() -> list[str]:
    return git("ls-files", "--", *HASHED).split()


def files_on_disk() -> list[Path]:
    return sorted(path for folder in HASHED for path in (PROJECT_ROOT / folder).rglob("*") if path.is_file())


def test_hash_pinned_files_on_disk_have_lf_line_endings_only() -> None:
    files = files_on_disk()
    assert len(files) >= MIN_PINNED_FILES
    assert [str(path.relative_to(PROJECT_ROOT)) for path in files if b"\r" in path.read_bytes()] == []


@requires_git_checkout
def test_every_hash_pinned_file_is_checked_out_with_lf() -> None:
    files = tracked()
    assert len(files) >= MIN_PINNED_FILES
    attributes = git("check-attr", "eol", "--", *files).splitlines()
    assert len(attributes) == len(files)
    assert all(line.endswith(": eol: lf") for line in attributes), [a for a in attributes if not a.endswith("lf")]


@requires_git_checkout
def test_hash_pinned_files_are_stored_and_present_with_lf_only() -> None:
    for line in git("ls-files", "--eol", "--", *HASHED).splitlines():
        index_eol, worktree_eol = line.split()[:2]
        assert index_eol in ("i/lf", "i/none") and worktree_eol in ("w/lf", "w/none"), line
    for relative in tracked():
        assert b"\r" not in (PROJECT_ROOT / relative).read_bytes(), relative


def test_the_corpus_hash_is_the_one_every_reference_pins() -> None:
    pinned = {json.loads(path.read_text(encoding="utf-8"))["corpus_sha256"]
              for path in (PROJECT_ROOT / "data" / "evaluation" / "references").glob("*.json")}
    assert pinned == {load_knowledge().corpus_sha256}
