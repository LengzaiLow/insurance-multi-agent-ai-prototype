"""Command-line interface.

    claims-assistant list      [--as-of YYYY-MM-DD]
    claims-assistant show      CLAIM_ID
    claims-assistant validate  CLAIM_ID [--as-of YYYY-MM-DD] [--json]
    claims-assistant policies
    claims-assistant search    QUERY (--claim CLAIM_ID | --policy PRODUCT@VERSION) [--top-k N] [--json]
    claims-assistant llm-status
    claims-assistant trace     CLAIM_ID [--as-of YYYY-MM-DD]
    claims-assistant review    CLAIM_ID [--mode llm|deterministic] [--as-of YYYY-MM-DD] [--json | --markdown]
    claims-assistant evaluate  [--conditions deterministic,llm,llm_only] [--consistency-runs N] [--limit N]

Exit codes: 0 success, 1 claim or policy not found / invalid ID,
2 command-line usage error, 3 configuration or data-file error,
4 local LLM unavailable (Ollama not running, model not pulled, timeout).

Output is plain ASCII so it displays correctly in any Windows console.
"""

from __future__ import annotations

import argparse
import io
import json
import re
import sys
from collections.abc import Callable, Mapping, Sequence
from datetime import date, datetime
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from claims_assistant.claim_schema import check_iso_date, preview
from claims_assistant.claims_repository import (
    ClaimNotFoundError,
    ClaimsDataError,
    ClaimsRepository,
    InvalidClaimIdError,
)
from claims_assistant.config import PROJECT_ROOT, ConfigError, Settings
from claims_assistant.evaluation.runner import CONDITIONS, run_evaluation, write_results
from claims_assistant.evaluation.summary import render_summary
from claims_assistant.llm.agent import AgentRun, run_review_agent
from claims_assistant.llm.client import LLMError, OllamaChatClient, OllamaStatus, check_ollama
from claims_assistant.llm.prompts import PROMPT_VERSION
from claims_assistant.llm.tools import ReviewToolbox
from claims_assistant.logging_config import configure_logging
from claims_assistant.policies import (
    PolicyDataError,
    PolicyLibrary,
    PolicyNotFoundError,
    PolicyRetriever,
    RetrievedClause,
    policy_key_for_claim,
)
from claims_assistant.policies.retriever import MAX_TOP_K
from claims_assistant.reporting.render import render_markdown, render_text
from claims_assistant.review import ReviewService
from claims_assistant.validation import (
    MISSING_STATUSES,
    FieldStatus,
    ValidationFinding,
    ValidationReport,
    validate_claim,
)

EXIT_OK = 0
EXIT_CLAIM_ERROR = 1  # claim or policy not found, or a malformed ID
EXIT_USAGE_ERROR = 2  # argparse's own convention for bad arguments
EXIT_DATA_ERROR = 3
EXIT_LLM_ERROR = 4

DISCLAIMER = (
    "Data-completeness check only - not a coverage, liability or payment decision. "
    "A human claims officer must review every claim."
)
POLICY_NOTICE = "Policy wording is FICTIONAL. Each citation gives the source file and line."

_POLICY_KEY = re.compile(r"([A-Z]{2,6}-[A-Z]{2,8})@([0-9]{4}\.[0-9]{1,2})")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="claims-assistant",
        description="Preliminary review helper for FICTIONAL motor insurance claims (decision support only).",
        epilog=DISCLAIMER,
    )
    commands = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    list_cmd = commands.add_parser("list", help="list claims with a data-completeness summary")
    list_cmd.add_argument("--as-of", type=_as_of_date, help="assessment date, YYYY-MM-DD (default: today)")

    show_cmd = commands.add_parser("show", help="print a stored claim record as JSON")
    show_cmd.add_argument("claim_id", help="claim ID, e.g. CLM-1001")

    validate_cmd = commands.add_parser("validate", help="check one claim for missing or invalid information")
    validate_cmd.add_argument("claim_id", help="claim ID, e.g. CLM-1001")
    validate_cmd.add_argument("--as-of", type=_as_of_date, help="assessment date, YYYY-MM-DD (default: today)")
    validate_cmd.add_argument("--json", action="store_true", help="print the report as JSON")

    commands.add_parser("policies", help="list the fictional policy documents")

    search_cmd = commands.add_parser("search", help="keyword search of one policy version's clauses")
    search_cmd.add_argument("query", help='search text, e.g. "windscreen excess"')
    scope = search_cmd.add_mutually_exclusive_group(required=True)
    scope.add_argument("--claim", help="search the policy version recorded on this claim")
    scope.add_argument("--policy", type=_policy_key, help="search this policy, e.g. FMI-COMP@2025.1")
    search_cmd.add_argument("--top-k", type=int, default=3, help=f"number of clauses, 1-{MAX_TOP_K} (default 3)")
    search_cmd.add_argument("--json", action="store_true", help="print results as JSON")

    commands.add_parser("llm-status", help="check that Ollama is running and the configured model is pulled")

    trace_cmd = commands.add_parser("trace", help="run the LLM agent on a claim and show every tool call")
    trace_cmd.add_argument("claim_id", help="claim ID, e.g. CLM-1004")
    trace_cmd.add_argument("--as-of", type=_as_of_date, help="assessment date, YYYY-MM-DD (default: today)")

    review_cmd = commands.add_parser("review", help="generate a preliminary review report for a claims officer")
    review_cmd.add_argument("claim_id", help="claim ID, e.g. CLM-1004")
    review_cmd.add_argument("--mode", choices=["llm", "deterministic"], default="llm",
                            help="llm: local model with tools (default); deterministic: rules only, no model")
    review_cmd.add_argument("--as-of", type=_as_of_date, help="assessment date, YYYY-MM-DD (default: today)")
    output = review_cmd.add_mutually_exclusive_group()
    output.add_argument("--json", action="store_true", help="print the report as JSON")
    output.add_argument("--markdown", action="store_true", help="print the report as Markdown")
    review_cmd.add_argument("--no-audit", action="store_true", help="do not write an audit record")

    eval_cmd = commands.add_parser("evaluate", help="run the evaluation benchmark and write results")
    eval_cmd.add_argument("--conditions", default=",".join(CONDITIONS),
                          help=f"comma-separated subset of: {', '.join(CONDITIONS)}")
    eval_cmd.add_argument("--consistency-runs", type=int, default=0,
                          help="repeat LLM reviews N times per claim to measure consistency (0 = skip)")
    eval_cmd.add_argument("--consistency-temperature", type=float, default=0.6)
    eval_cmd.add_argument("--limit", type=int, help="only evaluate the first N benchmark claims")
    eval_cmd.add_argument("--output", type=Path,
                          help="results folder (default: evaluation/results/<timestamp>, also copied to latest/)")
    return parser


def run(argv: Sequence[str] | None, settings: Settings) -> int:
    """Parse ``argv``, run one command and return a process exit code.

    Kept separate from ``main`` so tests can call it with explicit settings
    and no dependence on the real environment or a ``.env`` file.
    """
    args = build_parser().parse_args(argv)
    handler = _COMMANDS[args.command]
    try:
        return handler(args, settings)
    except (ClaimsDataError, PolicyDataError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return EXIT_DATA_ERROR
    except (InvalidClaimIdError, ClaimNotFoundError, PolicyNotFoundError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return EXIT_CLAIM_ERROR


def main(argv: Sequence[str] | None = None) -> int:
    """Console entry point: read .env, build settings, configure logging, run."""
    # Claim text is untrusted and could contain characters a legacy Windows
    # code page cannot print; escape them instead of crashing.
    for stream in (sys.stdout, sys.stderr):
        if isinstance(stream, io.TextIOWrapper):
            stream.reconfigure(errors="backslashreplace")

    load_dotenv(PROJECT_ROOT / ".env", override=False)
    try:
        settings = Settings.from_env()
    except ConfigError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return EXIT_DATA_ERROR
    configure_logging(settings.log_level)
    return run(argv, settings)


# --------------------------------------------------------------------------
# Commands
# --------------------------------------------------------------------------


def _cmd_list(args: argparse.Namespace, settings: Settings) -> int:
    repository = ClaimsRepository.from_json_file(settings.claims_data_path)
    print(format_claim_list(repository, args.as_of or date.today()))
    return EXIT_OK


def _cmd_show(args: argparse.Namespace, settings: Settings) -> int:
    record = ClaimsRepository.from_json_file(settings.claims_data_path).get(args.claim_id)
    print(json.dumps(record, indent=2))
    return EXIT_OK


def _cmd_validate(args: argparse.Namespace, settings: Settings) -> int:
    record = ClaimsRepository.from_json_file(settings.claims_data_path).get(args.claim_id)
    report = validate_claim(record, as_of=args.as_of or date.today())
    print(report.model_dump_json(indent=2) if args.json else format_report(report))
    return EXIT_OK


def _cmd_policies(args: argparse.Namespace, settings: Settings) -> int:
    print(format_policy_list(PolicyLibrary.from_directory(settings.policies_dir)))
    return EXIT_OK


def _cmd_search(args: argparse.Namespace, settings: Settings) -> int:
    library = PolicyLibrary.from_directory(settings.policies_dir)
    if args.claim:
        record = ClaimsRepository.from_json_file(settings.claims_data_path).get(args.claim)
        product_id, version = policy_key_for_claim(record)
    else:
        product_id, version = args.policy
    try:
        results = PolicyRetriever(library).search(args.query, product_id, version, top_k=args.top_k)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return EXIT_USAGE_ERROR
    if args.json:
        print(json.dumps([_result_as_dict(result) for result in results], indent=2))
    else:
        print(format_search_results(args.query, product_id, version, results))
    return EXIT_OK


def _cmd_llm_status(args: argparse.Namespace, settings: Settings) -> int:
    status = check_ollama(settings)
    print(format_llm_status(status))
    return EXIT_OK if status.ready else EXIT_LLM_ERROR


def _cmd_trace(args: argparse.Namespace, settings: Settings) -> int:
    toolbox = ReviewToolbox(
        args.claim_id,
        repository=ClaimsRepository.from_json_file(settings.claims_data_path),
        library=PolicyLibrary.from_directory(settings.policies_dir),
        as_of=args.as_of or date.today(),
        max_calls=settings.max_tool_calls,
    )
    try:
        run = run_review_agent(OllamaChatClient(settings), toolbox)
    except LLMError as exc:
        print(f"LLM unavailable: {exc}", file=sys.stderr)
        return EXIT_LLM_ERROR
    print(format_agent_trace(run))
    return EXIT_OK


def _cmd_review(args: argparse.Namespace, settings: Settings) -> int:
    service = ReviewService(settings, client_factory=lambda: OllamaChatClient(settings))
    report = service.review(args.claim_id, mode=args.mode, as_of=args.as_of or date.today(), audit=not args.no_audit)
    if report.generation.fallback_reason:
        print(f"Warning: AI suggestions not included - {report.generation.fallback_reason}", file=sys.stderr)
    if args.json:
        print(report.model_dump_json(indent=2))
    elif args.markdown:
        print(render_markdown(report))
    else:
        print(render_text(report))
    return EXIT_OK


def _cmd_evaluate(args: argparse.Namespace, settings: Settings) -> int:
    conditions = [c.strip() for c in args.conditions.split(",") if c.strip()]
    try:
        results = run_evaluation(
            settings, conditions=conditions, consistency_runs=args.consistency_runs,
            consistency_temperature=args.consistency_temperature, limit=args.limit,
            progress=lambda message: print(message, file=sys.stderr, flush=True),
        )
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return EXIT_USAGE_ERROR
    results_root = PROJECT_ROOT / "evaluation" / "results"
    output = args.output or results_root / datetime.now().strftime("%Y%m%d-%H%M%S")
    json_path, md_path = write_results(results, output)
    if args.output is None:
        write_results(results, results_root / "latest")
    print(render_summary(results))
    print(f"Results written to {json_path} and {md_path}")
    return EXIT_OK


_COMMANDS: dict[str, Callable[[argparse.Namespace, Settings], int]] = {
    "evaluate": _cmd_evaluate,
    "review": _cmd_review,
    "list": _cmd_list,
    "show": _cmd_show,
    "validate": _cmd_validate,
    "policies": _cmd_policies,
    "search": _cmd_search,
    "llm-status": _cmd_llm_status,
    "trace": _cmd_trace,
}


# --------------------------------------------------------------------------
# Formatting
# --------------------------------------------------------------------------


def format_claim_list(repository: ClaimsRepository, as_of: date) -> str:
    rows = [("CLAIM ID", "INCIDENT", "POLICY", "DATA COMPLETENESS")]
    for claim_id in repository.claim_ids():
        record = repository.get(claim_id)
        report = validate_claim(record, as_of=as_of)
        policy = f"{_text_at(record, 'policy', 'product_id')} {_text_at(record, 'policy', 'version')}"
        rows.append((claim_id, _text_at(record, "incident", "type"), policy, _summary(report)))

    widths = [max(len(row[column]) for row in rows) for column in range(3)]
    # Pad the first three columns; the last column is left unpadded.
    lines = ["  ".join(cell.ljust(width) for cell, width in zip(row[:3], widths, strict=True)) + "  " + row[3]
             for row in rows]
    lines += ["", f"{len(repository)} claim(s), assessed as of {as_of.isoformat()}.", DISCLAIMER]
    return "\n".join(lines)


def format_report(report: ValidationReport) -> str:
    missing = [f for f in report.findings if f.status in MISSING_STATUSES]
    invalid = [f for f in report.findings if f.status is FieldStatus.INVALID]
    lines = [
        f"Claim {report.claim_id or '(no claim ID)'} - deterministic validation as of {report.as_of.isoformat()}",
        f"Data completeness: {_summary(report)}",
        "",
        "Missing information:",
        *_format_findings(missing),
        "",
        "Invalid or inconsistent values:",
        *_format_findings(invalid),
        "",
        f"Present and valid fields: {len(report.present_fields)}",
        "Unrecognised fields: " + (", ".join(report.unrecognised_fields) or "none"),
        "",
        DISCLAIMER,
    ]
    return "\n".join(lines)


def format_policy_list(library: PolicyLibrary) -> str:
    lines = ["PRODUCT   VERSION  CLAUSES  EFFECTIVE   TITLE"]
    for document in library.documents():
        effective = document.effective_from.isoformat() if document.effective_from else "-"
        lines.append(
            f"{document.product_id:<9} {document.version:<8} {len(document.clauses):<8} {effective:<11} "
            f"{document.title} ({document.source_file})"
        )
    lines += ["", POLICY_NOTICE]
    return "\n".join(lines)


def format_search_results(query: str, product_id: str, version: str, results: Sequence[RetrievedClause]) -> str:
    lines = [f'Search: "{preview(query, 60)}" in {product_id}@{version} (top {len(results)})']
    if not results:
        lines.append("  No clause matched any search term.")
    for result in results:
        clause = result.clause
        lines.append(
            f"{result.rank:>2}. {clause.citation_id}  {clause.title}  "
            f"(score {result.score:.3f}; matched: {', '.join(result.matched_terms)})"
        )
        lines.append(f"    {clause.source_file} line {clause.line}")
        lines.append(f"    {preview(clause.text, 150)}")
    lines += ["", POLICY_NOTICE]
    return "\n".join(lines)


def format_llm_status(status: OllamaStatus) -> str:
    lines = [
        f"Ollama host:      {status.host}",
        f"Reachable:        {'yes' if status.reachable else 'NO'}"
        + (f" (server {status.server_version})" if status.server_version else ""),
        f"Model:            {status.model} - {'available' if status.model_available else 'NOT AVAILABLE'}",
    ]
    if status.model_available:
        lines.append(f"Details:          {status.parameter_size or '?'} parameters, {status.quantization or '?'} "
                     f"quantisation, digest {(status.model_digest or '?')[:12]}")
        lines.append(f"Tool calling:     {'supported' if status.supports_tools else 'not reported'}")
    if status.error:
        lines.append(f"Problem:          {status.error}")
    lines.append(f"Ready for review: {'yes' if status.ready else 'NO'}")
    return "\n".join(lines)


def format_agent_trace(run: AgentRun) -> str:
    calls = len(run.llm_calls)
    draft_state = (f"valid on attempt {run.draft_attempts}" if run.draft
                   else f"INVALID after {run.draft_attempts} attempt(s): {'; '.join(run.draft_errors)}")
    lines = [
        f"Agent trace for {run.claim_id} (model {run.model}, prompt {PROMPT_VERSION})",
        f"Stop reason: {run.stop_reason} | {calls} LLM call(s), {run.total_llm_ms / 1000:.1f} s | draft: {draft_state}",
        "",
        "Tool calls chosen by the model:",
    ]
    for execution in run.toolbox.executions:
        arguments = json.dumps(execution.arguments, ensure_ascii=True) if isinstance(execution.arguments, dict) \
            else preview(execution.arguments, 80)
        if execution.ok:
            outcome = "ok" + (f": {', '.join(execution.citation_ids)}" if execution.citation_ids else "")
        else:
            outcome = f"REFUSED ({execution.error_kind}): {execution.error}"
        lines.append(f"  {execution.index}. {execution.name} {arguments} -> {outcome}")
    findings = run.toolbox.injection_findings
    lines += ["", f"Safety: {len(findings)} sentence(s) withheld from the model"
              + (f" ({', '.join(f.location for f in findings)})" if findings else "")]
    lines += ["", "Raw model draft (UNVALIDATED: guardrails are applied before anything reaches an officer):",
              run.draft.model_dump_json(indent=2) if run.draft else preview(run.raw_draft or "", 2000)]
    return "\n".join(lines)


def _result_as_dict(result: RetrievedClause) -> dict[str, Any]:
    clause = result.clause
    return {
        "rank": result.rank,
        "citation_id": clause.citation_id,
        "product_id": clause.product_id,
        "version": clause.version,
        "section": clause.section,
        "title": clause.title,
        "score": result.score,
        "matched_terms": result.matched_terms,
        "source_file": clause.source_file,
        "line": clause.line,
        "text": clause.text,
    }


def _format_findings(findings: Sequence[ValidationFinding]) -> list[str]:
    if not findings:
        return ["  none"]
    lines = []
    for finding in findings:
        lines.append(f"  - {finding.field_path} [{finding.requirement}, {finding.status}] {finding.label}")
        lines.append(f"      {finding.message}")
    return lines


def _summary(report: ValidationReport) -> str:
    verdict = "complete" if report.complete else "INCOMPLETE"
    if not report.findings:
        return verdict
    return f"{verdict} ({len(report.missing_fields)} missing, {len(report.invalid_fields)} invalid)"


def _text_at(record: Mapping[str, Any], *keys: str) -> str:
    """Read a nested text value for display, tolerating any shape of record."""
    value: Any = record
    for key in keys:
        if not isinstance(value, Mapping):
            return "?"
        value = value.get(key)
    return preview(value, 20) if isinstance(value, str) and value.strip() else "?"


def _as_of_date(text: str) -> date:
    problem = check_iso_date(text)
    if problem is not None:
        raise argparse.ArgumentTypeError(problem)
    return date.fromisoformat(text)


def _policy_key(text: str) -> tuple[str, str]:
    match = _POLICY_KEY.fullmatch(text.strip())
    if match is None:
        raise argparse.ArgumentTypeError(f"'{text}' is not a policy key like FMI-COMP@2025.1")
    return match.group(1), match.group(2)
