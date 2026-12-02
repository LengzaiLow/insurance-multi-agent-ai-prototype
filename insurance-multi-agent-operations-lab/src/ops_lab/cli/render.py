"""Terminal output: plain ASCII, wrapped, and safe for untrusted text.

Proposal text and model output are untrusted. Printed raw, they could carry terminal control
sequences (ANSI escapes can recolour, hide or rewrite what is on screen) or characters a
Windows console cannot show. Every string therefore goes through ``safe_text``:

* control characters, including ESC and the C1 range, are removed (tab and newline are kept);
* common typographic punctuation becomes its ASCII equivalent;
* anything else outside ASCII becomes ``?``.

Data goes to stdout. Errors and refusals go to stderr.
"""

from __future__ import annotations

import re
import sys
import textwrap
import unicodedata
from typing import TextIO

WIDTH = 100
_CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")
# Typographic punctuation -> ASCII (code points, so this source file stays ASCII).
_PUNCTUATION = str.maketrans({
    0x2018: "'", 0x2019: "'", 0x201A: "'", 0x201B: "'", 0x201C: '"', 0x201D: '"', 0x201E: '"',
    0x2013: "-", 0x2014: "-", 0x2212: "-", 0x2026: "...", 0x00A0: " ", 0x2022: "*", 0x2192: "->",
})


def safe_text(value: object) -> str:
    text = _CONTROL.sub("", str(value)).translate(_PUNCTUATION)
    text = "".join(ch for ch in unicodedata.normalize("NFKD", text) if not unicodedata.combining(ch))
    return text.encode("ascii", "replace").decode("ascii")


class Console:
    def __init__(self, out: TextIO | None = None, err: TextIO | None = None, width: int = WIDTH) -> None:
        self._out = out
        self._err = err
        self.width = width

    @property
    def out(self) -> TextIO:
        return self._out or sys.stdout

    @property
    def err(self) -> TextIO:
        return self._err or sys.stderr

    # ------------------------------------------------------------------ primitives

    def line(self, text: object = "") -> None:
        print(safe_text(text), file=self.out)

    def error(self, text: object = "") -> None:
        print(safe_text(text), file=self.err)

    def wrap(self, text: object, *, indent: int = 2, hang: int = 0, to_err: bool = False) -> None:
        """Print ``text`` wrapped; ``hang`` indents continuation lines further."""
        cleaned = safe_text(text)
        prefix = " " * indent
        for paragraph in cleaned.split("\n"):
            lines = textwrap.wrap(paragraph, width=self.width, initial_indent=prefix,
                                  subsequent_indent=prefix + " " * hang, break_on_hyphens=False) or [prefix]
            for line in lines:
                print(line.rstrip(), file=self.err if to_err else self.out)

    def heading(self, text: object) -> None:
        self.line()
        self.line(f"== {safe_text(text)}")

    def section(self, text: object) -> None:
        self.line()
        self.line(f"-- {safe_text(text)}")

    def field(self, label: str, value: object, *, indent: int = 2) -> None:
        self.wrap(f"{label}: {value}", indent=indent, hang=len(label) + 2)

    def table(self, headers: list[str], rows: list[list[object]], *, indent: int = 2, max_last: int | None = None) -> None:
        cells = [[safe_text(c) for c in row] for row in rows]
        widths = [len(h) for h in headers]
        for row in cells:
            for i, cell in enumerate(row[:-1]):
                widths[i] = max(widths[i], len(cell))
        prefix = " " * indent

        def fmt(row: list[str]) -> str:
            last = row[-1]
            if max_last and len(last) > max_last:
                last = last[: max_last - 3] + "..."
            return prefix + "  ".join(c.ljust(widths[i]) for i, c in enumerate(row[:-1])) + "  " + last

        self.line(fmt(headers).rstrip())
        for row in cells:
            self.line(fmt(row).rstrip())


def short(sha: str | None, n: int = 12) -> str:
    return f"{sha[:n]}..." if sha else "-"


def plural(n: int, word: str) -> str:
    return f"{n} {word}{'' if n == 1 else 's'}"
