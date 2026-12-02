"""The knowledge CLI runs through real, access-controlled sessions."""

from __future__ import annotations

from ops_lab.knowledge.cli import main


def run(capsys, *args: str) -> tuple[int, str]:
    code = main(list(args))
    output = capsys.readouterr().out
    output.encode("ascii")  # ASCII-only, for any Windows console
    return code, output


def test_check(capsys) -> None:
    code, output = run(capsys, "check")
    assert code == 0 and "RCS-IDV" in output and "injected instructions withheld from agents: 1" in output


def test_search_as_an_agent(capsys) -> None:
    code, output = run(capsys, "search", "online claim form abandonment rate", "--agent", "business-operations",
                       "--as-of", "2026-11-12", "--top-k", "3")
    assert code == 0 and output.splitlines()[1].startswith("1. BOP-METRICS@2026.1#2.1")


def test_show_refuses_what_the_agent_may_not_read(capsys) -> None:
    code, output = run(capsys, "show", "RCS-FRAUD-IND@2026.1#2.1", "--agent", "business-operations",
                       "--as-of", "2026-11-12")
    assert code == 1 and "REFUSED (confidential)" in output


def test_show_marks_withheld_sentences(capsys) -> None:
    code, output = run(capsys, "show", "BOP-CX@2026.1#3", "--agent", "risk-compliance", "--as-of", "2026-11-12")
    assert code == 0 and "1 sentence(s) withheld" in output and "postcode 2999" not in output


def test_examples_all_meet_expectations(capsys) -> None:
    code, output = run(capsys, "examples")
    assert code == 0 and "26/26 example queries met their expectations" in output
