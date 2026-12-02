"""Command-line access to the knowledge base, as an agent would see it.

    python -m ops_lab.knowledge check
    python -m ops_lab.knowledge search "online claim form abandonment" --agent business-operations
    python -m ops_lab.knowledge show RCS-IDV@2026.1#3.2 --agent business-operations
    python -m ops_lab.knowledge list --agent risk-compliance --as-of 2025-10-01
    python -m ops_lab.knowledge examples

Every command runs through a real ``KnowledgeSession`` for the chosen agent, so the access
rules, versioning and injection filtering are exactly what an agent gets. Output is
ASCII-only so it renders in any Windows console.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

from ops_lab.config import Settings
from ops_lab.contracts import AGENT_IDS, AgentPrincipal
from ops_lab.knowledge.base import KnowledgeBase
from ops_lab.knowledge.loader import KnowledgeDataError
from ops_lab.knowledge.session import KnowledgeError


def _out(text: str = "") -> None:
    print(text.encode("ascii", "replace").decode("ascii"))


def _wrap(text: str, width: int = 96, indent: str = "    ") -> str:
    words, lines, line = text.split(), [], ""
    for word in words:
        if line and len(line) + 1 + len(word) > width:
            lines.append(indent + line)
            line = word
        else:
            line = f"{line} {word}" if line else word
    if line:
        lines.append(indent + line)
    return "\n".join(lines)


def _session(kb: KnowledgeBase, agent: str, as_of: date):
    return kb.open_session(AgentPrincipal(agent_id=agent), as_of=as_of)


def cmd_check(kb: KnowledgeBase, _: argparse.Namespace) -> int:
    _out(f"corpus_sha256 {kb.corpus_sha256}")
    _out(f"{'document':<20} {'version':<8} {'effective':<23} {'owner':<20} {'class':<13} sections")
    for document in kb.documents():
        until = document.effective_to.isoformat() if document.effective_to else "open"
        _out(f"{document.doc_id:<20} {document.version:<8} {document.effective_from.isoformat()} to {until:<10} "
             f"{document.entry.owner_department:<20} {document.entry.classification:<13} {len(document.sections)}")
    _out(f"controls: {len(kb.controls)} ({sum(c.status == 'active' for c in kb.controls.values())} active)")
    findings = kb.injection_findings()
    _out(f"injected instructions withheld from agents: {len(findings)}")
    for finding in findings:
        _out(f"  {finding.location} [{finding.pattern}] {finding.excerpt}")
    return 0


def cmd_search(kb: KnowledgeBase, args: argparse.Namespace) -> int:
    session = _session(kb, args.agent, args.as_of)
    results = session.search(args.query, top_k=args.top_k)
    _out(f"{args.agent} as of {args.as_of.isoformat()}: {len(results)} result(s) for {args.query!r}")
    for passage in results:
        _out(f"{passage.rank}. {passage.citation_id}  score {passage.score}  [{passage.classification}, "
             f"{passage.access_basis}]  {passage.document_title} > {passage.section_title}")
        _out(f"    matched: {', '.join(passage.matched_terms)}")
        if args.text:
            _out(_wrap(passage.text))
    return 0


def cmd_show(kb: KnowledgeBase, args: argparse.Namespace) -> int:
    session = _session(kb, args.agent, args.as_of)
    try:
        passage = session.get_section(args.citation)
    except KnowledgeError as exc:
        _out(f"REFUSED ({exc.code}): {exc.message}")
        return 1
    _out(f"{passage.citation_id}  {passage.document_title} > {passage.part_title} > {passage.section_title}")
    _out(f"classification {passage.classification}, access {passage.access_basis}, sha256 {passage.sha256}")
    if passage.withheld_sentences:
        _out(f"note: {passage.withheld_sentences} sentence(s) withheld by the safety filter")
    _out(_wrap(passage.text, indent=""))
    return 0


def cmd_list(kb: KnowledgeBase, args: argparse.Namespace) -> int:
    session = _session(kb, args.agent, args.as_of)
    for summary in session.list_documents():
        _out(f"{summary.doc_id:<20} {summary.version:<8} {summary.classification:<13} {summary.access:<17} "
             f"{summary.readable_sections:>3} section(s)  {summary.title}")
    return 0


def cmd_examples(kb: KnowledgeBase, args: argparse.Namespace) -> int:
    spec = json.loads(Path(args.file).read_text(encoding="utf-8"))
    failures = 0
    for query in spec["queries"]:
        as_of = date.fromisoformat(query.get("as_of", spec["default_as_of"]))
        k = query.get("k", spec["default_k"])
        results = _session(kb, query["agent"], as_of).search(query["query"], top_k=5)
        ids = [p.citation_id for p in results]
        excluded = set(query.get("must_not_return_docs", []))
        ok = all(e in ids[:k] for e in query["expected_in_top_k"]) and not any(p.doc_id in excluded for p in results)
        failures += not ok
        _out(f"{'PASS' if ok else 'FAIL'} {query['id']} [{query['agent']} @ {as_of.isoformat()}] {query['query']}")
        _out(f"     purpose: {query['purpose']}")
        _out(f"     top {min(3, len(ids))}: {', '.join(ids[:3]) or '(no results)'}")
    _out(f"{len(spec['queries']) - failures}/{len(spec['queries'])} example queries met their expectations")
    return 1 if failures else 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m ops_lab.knowledge", description=__doc__.split("\n")[0])
    parser.add_argument("--dir", type=Path, default=None, help="knowledge base folder (default: settings)")
    sub = parser.add_subparsers(dest="command", required=True)

    def scoped(name: str, help_text: str) -> argparse.ArgumentParser:
        command = sub.add_parser(name, help=help_text)
        command.add_argument("--agent", choices=AGENT_IDS, default="business-operations")
        command.add_argument("--as-of", type=date.fromisoformat, default=date.today(), dest="as_of")
        return command

    sub.add_parser("check", help="load and validate the knowledge base")
    search = scoped("search", "search as an agent")
    search.add_argument("query")
    search.add_argument("--top-k", type=int, default=5, dest="top_k")
    search.add_argument("--text", action="store_true", help="also print passage text")
    show = scoped("show", "fetch one section by citation ID as an agent")
    show.add_argument("citation")
    scoped("list", "documents an agent can read")
    examples = sub.add_parser("examples", help="run the example queries and check their expectations")
    examples.add_argument("--file", default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    root = args.dir or Settings.from_env().knowledge_dir
    try:
        kb = KnowledgeBase.from_directory(root)
    except KnowledgeDataError as exc:
        _out(f"knowledge base error: {exc}")
        return 2
    if args.command == "examples" and args.file is None:
        args.file = str(Path(root) / "example_queries.json")
    handler = {"check": cmd_check, "search": cmd_search, "show": cmd_show, "list": cmd_list,
               "examples": cmd_examples}[args.command]
    try:
        return handler(kb, args)
    except KnowledgeError as exc:
        _out(f"REFUSED ({exc.code}): {exc.message}")
        return 1


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
