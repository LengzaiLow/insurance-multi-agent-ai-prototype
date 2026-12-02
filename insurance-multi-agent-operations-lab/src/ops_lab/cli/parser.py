"""Command definitions, help text and examples for ``opslab``."""

from __future__ import annotations

import argparse

DECISIONS = ("accept", "accept_with_conditions", "return_for_revision", "approve", "reject")
CHECKPOINTS = ("risk_review", "business_decision")

OVERVIEW = """\
Operate the Insurance Multi-Agent Operations Lab: a fictional insurer where a Business
Operations Agent and a Risk & Compliance Agent (local Ollama model) analyse process-change
proposals, and humans make every decision.

How a proposal flows:
  submit (Business Manager) -> business_analysis [agent] -> risk_consultation [agent]
  -> business_consolidation [agent] -> awaiting_risk_review [HUMAN Risk Reviewer]
  -> awaiting_business_decision [HUMAN Business Approver] -> approved_for_planning / rejected

Quick start (PowerShell, in the project folder):
  opslab staff                                             who the fictional staff are
  opslab llm-status                                        is the local model ready?
  opslab submit data\\proposals\\PRP-0002.json --as STF-006   a Business Manager submits
  opslab run                                               agents work until a human is needed
  opslab list                                              every workflow and its state
  opslab show WF-0001                                      one workflow in detail
  opslab findings WF-0001                                  what the agents concluded, with evidence
  opslab review WF-0001 --as STF-003                       open the package awaiting a decision
  opslab decide WF-0001 --as STF-003 --checkpoint risk_review --decision accept \\
      --rationale "..." --package-sha256 <hash shown by review>

Identity is simulated: --as names a fictional staff member and nothing checks it is you.
It demonstrates the authorisation rules; it is not authentication.

Use 'opslab <command> --help' for details and examples of each command."""


class _Formatter(argparse.RawDescriptionHelpFormatter):
    def __init__(self, prog: str) -> None:
        super().__init__(prog, max_help_position=30, width=100)


def _examples(*lines: str) -> str:
    return "examples:\n" + "\n".join(f"  {line}" for line in lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="opslab", description=OVERVIEW, formatter_class=_Formatter)
    parser.add_argument("--db", default=None, metavar="PATH",
                        help="workflow database (default: OPSLAB_DB_PATH or var/opslab.db)")
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--db", default=argparse.SUPPRESS, metavar="PATH", help="workflow database (default: var/opslab.db)")
    sub = parser.add_subparsers(dest="command", metavar="<command>", title="commands")

    def command(name: str, help_text: str, description: str, examples: str) -> argparse.ArgumentParser:
        return sub.add_parser(name, help=help_text, description=description, epilog=examples,
                              formatter_class=_Formatter, parents=[common])

    def as_option(p: argparse.ArgumentParser, *, required: bool, what: str) -> None:
        p.add_argument("--as", dest="as_staff", metavar="STF-xxx", required=required,
                       help=f"the fictional staff member {what} (simulated identity; see 'opslab staff')")

    # ------------------------------------------------------------------ setup and status
    command("staff", "list the fictional staff, their roles and departments",
            "List the fictional staff directory (data/staff.json). Choose who to act as with --as.\n"
            "Identity is simulated: nothing checks that you are the person you name.",
            _examples("opslab staff"))
    command("llm-status", "check that the local Ollama model is ready",
            "Check the local Ollama server and model (no download, no cloud API). The runner performs the\n"
            "same check before any agent step, so a stopped server never uses up a step's attempts.",
            _examples("opslab llm-status"))

    # ------------------------------------------------------------------ proposals and running
    p = command("submit", "submit a proposal as a Business Manager",
                "Submit a process-change proposal from a JSON file. Only a Business Manager may submit, and\n"
                "only as the person named in the file's submitted_by (filled from --as if it is missing).\n"
                "The agents start when the runner runs ('opslab run', or --run here).",
                _examples(r"opslab submit data\proposals\PRP-0002.json --as STF-006",
                          r"opslab submit data\proposals\PRP-0001.json --as STF-001 --run"))
    p.add_argument("file", help="proposal JSON file (see data/proposals/)")
    as_option(p, required=True, what="submitting the proposal (must be a Business Manager)")
    p.add_argument("--run", action="store_true", help="run the agents on it straight away")
    p.add_argument("--quiet", action="store_true", help="with --run: hide tool-level progress")

    p = command("run", "run pending agent steps (recovering interrupted ones first)",
                "Run the agents on every workflow in an automated state (or only the ones named), until each\n"
                "reaches a human checkpoint, a failure state or the end. Steps interrupted by a crash or Ctrl+C\n"
                "are recovered first: their attempt is recorded as abandoned and the step runs again, so no\n"
                "output is ever committed twice. Only one runner may work on a database at a time.\n"
                "The local model is checked first; if it is not ready, no step is started.",
                _examples("opslab run", "opslab run WF-0002", "opslab run --watch --interval 10"))
    p.add_argument("workflows", nargs="*", metavar="WF-xxxx", help="only these workflows")
    p.add_argument("--watch", action="store_true", help="keep running and poll for new work until Ctrl+C")
    p.add_argument("--interval", type=float, default=10.0, help="seconds between polls with --watch (default 10)")
    p.add_argument("--max-cycles", type=int, default=None, help=argparse.SUPPRESS)
    p.add_argument("--wait-lock", type=float, default=0.0, metavar="SECONDS",
                   help="if another runner holds the lock, wait up to this long for it (default: do not wait)")
    p.add_argument("--quiet", action="store_true", help="hide tool-level progress lines")

    # ------------------------------------------------------------------ viewing
    p = command("list", "list workflows and their current states",
                "List every workflow: its state, who it is waiting for, and its title.",
                _examples("opslab list", "opslab list --open", "opslab list --state awaiting_risk_review"))
    p.add_argument("--state", action="append", default=None, help="only this state (repeatable)")
    p.add_argument("--open", action="store_true", help="hide closed workflows")

    p = command("show", "inspect one workflow: state, steps, artifacts, approvals, next actions",
                "Show one workflow in detail: where it is, who acts next, every step attempt, every stored\n"
                "artifact with its SHA-256 and whether it was written by the model or is a deterministic\n"
                "fallback, the recorded human decisions, and an integrity check.",
                _examples("opslab show WF-0001"))
    p.add_argument("workflow", metavar="WF-xxxx")

    p = command("findings", "view the agents' analysis, risk findings and recommendation",
                "Show what the agents concluded for a revision: the Business analysis, the Risk consultation\n"
                "(questions, findings with severity, controls, verbatim evidence quotes and verified\n"
                "citations) and the consolidated recommendation. Each output is labelled MODEL OUTPUT or\n"
                "DETERMINISTIC FALLBACK. Source text is not shown here; see 'opslab citation'.",
                _examples("opslab findings WF-0001", "opslab findings WF-0001 --revision 1"))
    p.add_argument("workflow", metavar="WF-xxxx")
    p.add_argument("--revision", type=int, default=None, help="revision to show (default: current)")

    p = command("evidence", "view what each agent retrieved: searches, passages, refusals",
                "Show the retrieval record of each agent step: the searches it made, every passage it\n"
                "received (with classification and access basis), refused access attempts, injected text that\n"
                "was withheld, and which passages its output cites. Records are written by the orchestrator,\n"
                "not the agents, and the review package pins them by hash.",
                _examples("opslab evidence WF-0001"))
    p.add_argument("workflow", metavar="WF-xxxx")
    p.add_argument("--revision", type=int, default=None, help="revision to show (default: current)")

    p = command("citation", "read a cited knowledge-base section (if your department may)",
                "Show the text of one knowledge-base section, applying the classification rules to the\n"
                "department of the person you act as. Shared: anyone. Restricted: the owning department, or\n"
                "a participant of a workflow whose agent outputs cite it (--workflow). Confidential: the\n"
                "owning department only.",
                _examples("opslab citation BOP-METRICS@2026.1#3.2",
                          "opslab citation RCS-CLAIMS-INTAKE@2026.1#3.2 --as STF-003",
                          "opslab citation RCS-CLAIMS-INTAKE@2026.1#3.1 --as STF-002 --workflow WF-0001"))
    p.add_argument("citation_id", metavar="CITATION")
    as_option(p, required=False, what="reading the section")
    p.add_argument("--workflow", default=None, metavar="WF-xxxx", help="the workflow whose outputs cite the section")

    p = command("messages", "view agent-to-agent messages and handoffs",
                "Show every message in a workflow (task assignments, the consultation request and response,\n"
                "approval requests and decisions, notices) and the handoffs between agents and humans.\n"
                "Agents never message each other directly: the orchestrator validates and routes each\n"
                "message, and the routing rules are checked again when it is read back.",
                _examples("opslab messages WF-0001"))
    p.add_argument("workflow", metavar="WF-xxxx")

    p = command("metrics", "view measured model, tool and timing metrics",
                "Show measured metrics for a workflow: model calls, inference time, tokens, tool calls,\n"
                "draft repairs, failures and time to each state. Every number comes from the audit log;\n"
                "a metric that was not recorded is shown as missing, never as zero.",
                _examples("opslab metrics WF-0001", "opslab metrics WF-0001 --json"))
    p.add_argument("workflow", metavar="WF-xxxx")
    p.add_argument("--json", action="store_true", help="print the metrics as JSON")

    p = command("audit", "view the hash-chained audit log",
                "Show audit events (newest last), for one workflow or the whole database. Events carry\n"
                "metadata only: never model text or confidential source text.",
                _examples("opslab audit WF-0001", "opslab audit WF-0001 --type agent.tool_call",
                          "opslab audit --type approval --limit 20"))
    p.add_argument("workflow", nargs="?", default=None, metavar="WF-xxxx")
    p.add_argument("--type", action="append", default=None, metavar="PREFIX",
                   help="only event types starting with this (repeatable), e.g. agent. or approval")
    p.add_argument("--limit", type=int, default=None, help="only the last N events")

    p = command("verify", "check workflow integrity (audit chain, hashes, state replay)",
                "Verify integrity: the audit hash chain, the governance triggers, every stored hash, a replay\n"
                "of every state change, and the link between gate transitions and human approvals.",
                _examples("opslab verify", "opslab verify WF-0001"))
    p.add_argument("workflows", nargs="*", metavar="WF-xxxx", help="workflows to verify (default: all)")

    # ------------------------------------------------------------------ human decisions
    p = command("review", "open the package awaiting a human decision, with its SHA-256",
                "Show exactly what a human checkpoint asks you to review: the package and every artifact it\n"
                "pins, and the package's SHA-256. Your decision must quote that hash, so it is tied to\n"
                "what you reviewed. With --as, also checks (advisory) whether that person may decide.",
                _examples("opslab review WF-0001 --as STF-003", "opslab review WF-0001 --as STF-002"))
    p.add_argument("workflow", metavar="WF-xxxx")
    as_option(p, required=False, what="reviewing")

    p = command("decide", "record a human Risk Review or Business decision",
                "Record a decision at a human checkpoint through the Approval Service, which checks the\n"
                "role, segregation of duties, the workflow state and that --package-sha256 is exactly the\n"
                "package awaiting the decision. You are asked to confirm by typing the workflow ID\n"
                "(or pass --yes). Refusals are explained and recorded in the audit log.\n\n"
                "Risk review (Risk Reviewer):        accept | accept_with_conditions | return_for_revision\n"
                "Business decision (Business Approver): approve | reject | return_for_revision",
                _examples(
                    'opslab decide WF-0001 --as STF-003 --checkpoint risk_review --decision accept_with_conditions '
                    '--condition "Keep identity re-verification" --rationale "Findings are evidenced" '
                    "--package-sha256 <hash>",
                    'opslab decide WF-0001 --as STF-002 --checkpoint business_decision --decision approve '
                    '--rationale "Benefits justify planning with the conditions" --package-sha256 <hash>',
                    'opslab decide WF-0001 --as STF-003 --checkpoint risk_review --decision return_for_revision '
                    '--rationale "CHG-4 must be redesigned" --package-sha256 <hash>'))
    p.add_argument("workflow", metavar="WF-xxxx")
    as_option(p, required=True, what="deciding")
    p.add_argument("--checkpoint", required=True, choices=CHECKPOINTS)
    p.add_argument("--decision", required=True, choices=DECISIONS)
    p.add_argument("--rationale", required=True, help="why (at least 10 characters; recorded)")
    p.add_argument("--condition", action="append", default=[], metavar="TEXT",
                   help="a condition (repeatable; only with accept_with_conditions)")
    p.add_argument("--package-sha256", required=True, metavar="HASH", dest="package_sha256",
                   help="the full SHA-256 shown by 'opslab review'")
    p.add_argument("--yes", action="store_true", help="confirm without the interactive prompt")

    p = command("resubmit", "resubmit a returned proposal as a new revision (submitter only)",
                "After a checkpoint returns a proposal for revision, its submitter resubmits a revised file.\n"
                "The workflow starts again at business_analysis as revision N+1; earlier revisions and\n"
                "decisions stay in the record.",
                _examples(r"opslab resubmit WF-0001 data\proposals\PRP-0001.json --as STF-001 --run"))
    p.add_argument("workflow", metavar="WF-xxxx")
    p.add_argument("file", help="revised proposal JSON file")
    as_option(p, required=True, what="resubmitting (must be the submitter)")
    p.add_argument("--run", action="store_true", help="run the agents on it straight away")
    p.add_argument("--quiet", action="store_true", help="with --run: hide tool-level progress")

    p = command("retry", "retry a failed step (AI Operator; Risk Reviewer for risk consultations)",
                "Ask for a failed step to be tried again. Allowed from business_analysis_failed and\n"
                "business_consolidation_failed (AI Operator) and from risk_consultation_failed (AI Operator\n"
                "or Risk Reviewer). The attempt budget restarts.",
                _examples('opslab retry WF-0001 --as STF-005 --reason "Ollama was restarted"',
                          'opslab retry WF-0001 --as STF-003 --reason "Retry the consultation" --run'))
    p.add_argument("workflow", metavar="WF-xxxx")
    as_option(p, required=True, what="asking for the retry")
    p.add_argument("--reason", required=True, help="why (recorded)")
    p.add_argument("--run", action="store_true", help="run the retried step straight away")
    p.add_argument("--quiet", action="store_true", help="with --run: hide tool-level progress")

    p = command("withdraw", "withdraw a proposal (submitter only)",
                "Withdraw a proposal that is waiting for a human, returned, or failed. Only its submitter may.",
                _examples('opslab withdraw WF-0001 --as STF-001 --reason "Superseded by WF-0003"'))
    p.add_argument("workflow", metavar="WF-xxxx")
    as_option(p, required=True, what="withdrawing (must be the submitter)")
    p.add_argument("--reason", required=True, help="why (recorded)")
    return parser
