"""One handler per ``opslab`` command. Handlers format and print; the application layer decides.

Handlers read through ``ops_lab.app.queries`` and act through ``ops_lab.app.actions`` and
``ops_lab.app.runner``. They never touch SQLite directly.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from ops_lab.app import IDENTITY_NOTICE, LabApp, acting_as, actions, queries, runner
from ops_lab.app.access import read_section
from ops_lab.app.errors import InputError
from ops_lab.app.identity import ActingAs, staff_name
from ops_lab.cli.render import Console, plural, short
from ops_lab.config import Settings
from ops_lab.contracts import SEVERITY_ORDER
from ops_lab.knowledge import KnowledgeBase
from ops_lab.metrics import workflow_metrics
from ops_lab.staff import StaffDirectory
from ops_lab.workflows import verify_workflow


@dataclass
class Context:
    console: Console
    settings: Settings
    open_app: Callable[[], LabApp]
    llm_check: Callable[[Settings], Any]
    input_fn: Callable[[str], str]
    is_interactive: Callable[[], bool]
    sleep: Callable[[float], None] = time.sleep
    _app: LabApp | None = None
    _staff: StaffDirectory | None = None
    _knowledge: KnowledgeBase | None = None

    @property
    def app(self) -> LabApp:
        """Opens the workflow database (creating it if needed). Only commands that use workflows call this."""
        if self._app is None:
            self._app = self.open_app()
        return self._app

    @property
    def staff(self) -> StaffDirectory:
        if self._app is not None:
            return self._app.staff
        if self._staff is None:
            self._staff = StaffDirectory.from_json_file(self.settings.staff_path)
        return self._staff

    @property
    def knowledge(self) -> KnowledgeBase:
        if self._app is not None:
            return self._app.knowledge
        if self._knowledge is None:
            self._knowledge = KnowledgeBase.from_directory(self.settings.knowledge_dir)
        return self._knowledge

    def close(self) -> None:
        if self._app is not None:
            self._app.close()


def _wid(value: str) -> str:
    return actions.workflow_id(value)


def _identity_line(c: Console, actor: ActingAs) -> None:
    c.line(f"Acting as {actor.describe()}")
    c.wrap(f"({IDENTITY_NOTICE})", indent=2)


# ====================================================================== staff / llm-status


def cmd_staff(ctx: Context, args: Any) -> int:
    c = ctx.console
    c.heading("Fictional staff directory (data/staff.json)")
    rows = [[m.staff_id, m.name, m.department, ", ".join(m.roles), "active" if m.active else "INACTIVE"]
            for m in ctx.staff.members()]
    c.table(["ID", "NAME", "DEPARTMENT", "ROLES", "STATUS"], rows)
    c.line()
    c.wrap("Who may do what: business_manager submits, resubmits and withdraws their own proposals; risk_reviewer "
           "decides the risk review (and may retry a failed risk consultation); business_approver makes the business "
           "decision; ai_operator retries failed agent steps. Nobody decides on their own proposal, and the two "
           "checkpoints need two different people.", indent=0)
    c.line()
    c.wrap(IDENTITY_NOTICE, indent=0)
    return 0


def cmd_llm_status(ctx: Context, args: Any) -> int:
    c = ctx.console
    status = ctx.llm_check(ctx.settings)
    c.heading("Local model status")
    c.field("Ollama server", f"{status.host} ({'reachable' if status.reachable else 'NOT reachable'})")
    if status.server_version:
        c.field("Server version", status.server_version)
    c.field("Model", f"{status.model} ({'available' if status.model_available else 'NOT available'})")
    if status.supports_tools is not None:
        c.field("Tool calling", "supported" if status.supports_tools else "NOT supported")
    c.line()
    if status.ready:
        c.line("READY: the agents can run (inference stays on this machine).")
        return 0
    c.line(f"NOT READY: {status.problem or 'the model cannot be used'}")
    c.wrap("Start Ollama (for example by opening the Ollama app), check 'ollama list', and run this command again. "
           "Nothing is downloaded automatically.", indent=2)
    return 2


# ====================================================================== submit / run


@dataclass
class ProgressPrinter:
    """Prints the engine's progress events as they are committed (metadata only, never model text)."""

    console: Console
    quiet: bool = False
    outputs: dict[str, int] = field(default_factory=dict)  # agent.run outcomes seen

    def __call__(self, event_type: str, workflow_id: str, d: dict[str, Any]) -> None:
        c, now = self.console, datetime.now().strftime("%H:%M:%S")
        pad = " " * 11
        agent = queries.AGENT_NAMES.get(str(d.get("agent", "")).split(":")[-1], "")
        if event_type == "step.started":
            c.line(f"[{now}] {workflow_id} {d.get('state')}: {agent} started (attempt {d.get('attempt')} of "
                   f"{d.get('max_attempts')})")
        elif event_type == "agent.tool_call" and not self.quiet:
            argument = d.get("query") or d.get("citation_id") or d.get("control_id") or ""
            c.line(f"{pad}tool {d.get('tool')}({argument}) -> {d.get('code')}")
        elif event_type == "agent.llm_call" and not self.quiet:
            problem = "" if d.get("outcome") == "ok" else f" - {d.get('outcome')}"
            c.line(f"{pad}model {d.get('phase')} round {d.get('round')}: {(d.get('duration_ms') or 0) / 1000:.1f} s, "
                   f"{d.get('tool_calls_requested')} tool call(s) requested{problem}")
        elif event_type == "agent.input_sanitised":
            c.line(f"{pad}safety filter withheld proposal text at {d.get('location')} ({d.get('pattern')})")
        elif event_type == "knowledge.access_denied":
            c.line(f"{pad}access refused: {d.get('target')} ({d.get('code')}); recorded in the audit log")
        elif event_type == "agent.run":
            outcome = str(d.get("outcome"))
            self.outputs[outcome] = self.outputs.get(outcome, 0) + 1
            label = {"model": "MODEL OUTPUT", "model_incomplete": "MODEL OUTPUT (model reported it incomplete)",
                     "fallback": "DETERMINISTIC FALLBACK (not model output)", "error": "NO OUTPUT (error)"}.get(
                outcome, outcome)
            reason = f" [{d['reason_code']}]" if d.get("reason_code") else ""
            c.line(f"{pad}agent finished: {label}{reason}; {d.get('llm_calls')} model call(s), "
                   f"{d.get('tool_calls')} tool call(s), {(d.get('llm_time_ms') or 0) / 1000:.1f} s inference, "
                   f"{d.get('draft_attempts')} draft(s)")
        elif event_type == "step.succeeded":
            c.line(f"[{now}] {workflow_id} {d.get('state')} finished ({d.get('outcome')}) -> {d.get('to')}")
        elif event_type in ("step.failed", "step.output_rejected"):
            what = "output rejected by the workflow checks" if event_type == "step.output_rejected" else "failed"
            c.line(f"[{now}] {workflow_id} {d.get('state')} attempt {d.get('attempt')} of {d.get('max_attempts')} "
                   f"{what}: {d.get('error')}")
        elif event_type == "step.exhausted":
            c.line(f"[{now}] {workflow_id} {d.get('state')} gave up after {d.get('attempts')} attempt(s) -> "
                   f"{d.get('to')} (a human must retry or withdraw)")
        elif event_type == "step.abandoned":
            c.line(f"[{now}] {workflow_id} recovered an interrupted attempt of {d.get('state')} (attempt "
                   f"{d.get('attempt')}); it counts as a failed attempt and the step will run again")


def _print_run_report(ctx: Context, report: runner.RunReport, elapsed: float) -> int:
    c, app = ctx.console, ctx.app
    if report.recovered:
        c.line(f"Recovered {plural(len(report.recovered), 'interrupted step attempt')} (marked abandoned).")
    for workflow_id, state in report.not_runnable:
        c.line(f"{workflow_id} is not waiting for an agent (state {state}); nothing to run for it.")
    if not report.pending:
        if not report.not_runnable:
            c.line("Nothing to run: no workflow is waiting for an agent.")
        return 0
    if report.model_unavailable:
        c.error(f"NOT RUN: the local model is not ready ({report.model.problem}).")
        c.wrap("No agent step was started, so no attempt was used up. Start Ollama, check 'opslab llm-status', "
               "then run again.", indent=2, to_err=True)
        return 2
    c.heading(f"Run finished in {elapsed:.1f} s")
    for outcome in report.outcomes:
        workflow = app.store.require_workflow(outcome.workflow_id)
        c.line(f"{outcome.workflow_id}: {outcome.state_before} -> {outcome.state_after}  "
               f"(waiting for {queries.waiting_for(app.definition, workflow)})")
        if outcome.error:
            c.wrap(f"Could not run: {outcome.error}", indent=4)
        for action in queries.next_actions(app.definition, workflow):
            c.wrap(f"next: {action.who} -> {action.command}", indent=4, hang=6)
    return 0 if not any(o.error for o in report.outcomes) else 1


def _run(ctx: Context, workflow_ids: list[str] | None, *, quiet: bool, wait_lock: float = 0.0) -> int:
    started = time.perf_counter()
    printer = ProgressPrinter(ctx.console, quiet=quiet)
    report = runner.run_once(ctx.app, workflow_ids=workflow_ids, observer=printer, wait_lock=wait_lock)
    code = _print_run_report(ctx, report, time.perf_counter() - started)
    if printer.outputs:
        c = ctx.console
        parts = ", ".join(f"{n} {k}" for k, n in sorted(printer.outputs.items()))
        c.line(f"Agent outputs in this run: {parts} (model = written by the local model; fallback = rules-only).")
    return code


def cmd_submit(ctx: Context, args: Any) -> int:
    c, app = ctx.console, ctx.app
    actor = acting_as(app.staff, args.as_staff)
    _identity_line(c, actor)
    result = actions.submit(app, args.file, actor)
    wid = result.workflow.workflow_id
    c.line()
    c.line(f"SUBMITTED {wid} revision {result.workflow.revision}: '{result.proposal.title}'")
    c.line(f"  {plural(len(result.proposal.proposed_changes), 'proposed change')}: {', '.join(result.proposal.change_ids)}")
    c.line(f"  State: {result.workflow.state} (the Business Operations Agent analyses it when the runner runs)")
    for note in result.withheld:
        c.wrap(f"Safety filter: {note}. The agents will not see that text.", indent=2)
    if args.run:
        c.line()
        return _run(ctx, [wid], quiet=args.quiet)
    c.line(f"  Next: opslab run {wid}")
    return 0


def cmd_run(ctx: Context, args: Any) -> int:
    workflow_ids = [_wid(w) for w in args.workflows] or None
    if args.wait_lock < 0 or args.wait_lock > 600:
        raise InputError("--wait-lock must be between 0 and 600 seconds")
    if not args.watch:
        return _run(ctx, workflow_ids, quiet=args.quiet, wait_lock=args.wait_lock)
    if workflow_ids:
        raise InputError("--watch processes every pending workflow; do not name workflows with it")
    c = ctx.console
    c.line(f"Runner started (polling every {args.interval:g} s; press Ctrl+C to stop).")
    printer = ProgressPrinter(c, quiet=args.quiet)

    def on_cycle(cycle: int, report: runner.RunReport) -> None:
        if report.recovered:
            c.line(f"Recovered {plural(len(report.recovered), 'interrupted step attempt')} (marked abandoned).")
        if report.model_unavailable:
            c.line(f"Waiting: {len(report.pending)} workflow(s) need the model, which is not ready "
                   f"({report.model.problem}).")
        for outcome in report.outcomes:
            c.line(f"{outcome.workflow_id}: {outcome.state_before} -> {outcome.state_after}"
                   + (f" ({outcome.error})" if outcome.error else ""))

    runner.watch(ctx.app, interval=args.interval, observer=printer, on_cycle=on_cycle, sleep=ctx.sleep,
                 max_cycles=args.max_cycles)
    return 0


# ====================================================================== list / show


def cmd_list(ctx: Context, args: Any) -> int:
    c, app = ctx.console, ctx.app
    states = args.state
    summaries = queries.list_workflows(app, states=states)
    if args.open:
        summaries = [s for s in summaries if s.category != "closed"]
    if not summaries:
        c.line("No workflows" + (" match" if states or args.open else " yet: submit one with 'opslab submit'") + ".")
        return 0
    rows = [[s.workflow_id, s.revision, s.state, s.waiting_for, s.submitted_by, s.updated_at[:19].replace("T", " "),
             s.title] for s in summaries]
    c.table(["WORKFLOW", "REV", "STATE", "WAITING FOR", "SUBMITTER", "UPDATED (UTC)", "TITLE"], rows, max_last=48)
    return 0


def cmd_show(ctx: Context, args: Any) -> int:
    c, app = ctx.console, ctx.app
    detail = queries.workflow_detail(app, _wid(args.workflow))
    s, w = detail.summary, detail.workflow
    c.heading(f"{s.workflow_id}: '{s.title}'")
    c.field("State", f"{s.state} ({s.category}); waiting for {s.waiting_for}")
    c.field("Revision", f"{w.revision} (retry epoch {w.retry_epoch})")
    c.field("Submitted by", staff_name(app.staff, w.submitted_by))
    c.field("Created / updated (UTC)", f"{w.created_at} / {w.updated_at}")
    if detail.proposal is not None:
        c.section(f"Proposal (revision {w.revision})")
        for change in detail.proposal.proposed_changes:
            c.wrap(f"{change.change_id}  {change.summary}", indent=2, hang=6)
    c.section("Next actions")
    if not detail.next_actions:
        c.line("  none: the workflow is closed")
    for action in detail.next_actions:
        c.wrap(f"{action.action}: {action.who}", indent=2, hang=4)
        c.wrap(action.command, indent=6)
    if detail.checkpoint is not None:
        c.wrap(f"Package awaiting {detail.checkpoint.checkpoint}: {detail.checkpoint.package.artifact_id} "
               f"sha256 {detail.checkpoint.package_sha256}", indent=2, hang=4)
    c.section("Agent steps (every attempt, from the step-run table)")
    if not detail.step_runs:
        c.line("  none yet")
    for run in detail.step_runs:
        agent = run.agent_run
        made = ""
        if agent is not None:
            made = {"model": "model output", "model_incomplete": "model output (incomplete)",
                    "fallback": "DETERMINISTIC FALLBACK", "error": "no output"}.get(agent.outcome, agent.outcome)
            made = f"  {made}, {agent.llm_calls} model call(s), {agent.tool_calls} tool call(s)"
        duration = f"{run.duration_s:.1f} s" if run.duration_s is not None else "-"
        c.line(f"  rev {run.revision} {run.state:<23} attempt {run.attempt}  {run.status:<9} {duration:>8}{made}")
        if run.error:
            c.wrap(f"error: {run.error}", indent=6, hang=7)
    c.section("Artifacts (immutable; each pinned by its SHA-256)")
    for a in detail.artifacts:
        made = f"  [{a.provenance.label}]" if a.provenance.produced_by else ""
        c.line(f"  rev {a.revision} {a.artifact_id} {a.kind:<27} by {a.producer:<26} sha256 {short(a.sha256)}{made}")
    c.section("Human decisions")
    if not detail.approvals:
        c.line("  none yet")
    for apr in detail.approvals:
        c.wrap(f"rev {apr.revision} {apr.checkpoint}: {apr.decision} by {staff_name(app.staff, apr.decider_id)} at "
               f"{apr.decided_at} ({apr.approval_id})", indent=2, hang=4)
        c.wrap(f"rationale: {apr.rationale}", indent=6, hang=11)
        for condition in apr.conditions:
            c.wrap(f"condition: {condition}", indent=6, hang=11)
        c.line(f"      reviewed package sha256 {apr.reviewed_artifact_sha256}")
    c.section("Integrity")
    if detail.integrity.ok:
        c.line("  OK: audit chain, triggers, hashes and state replay all verified")
    else:
        for problem in detail.integrity.problems:
            c.wrap(f"PROBLEM: {problem}", indent=2, hang=9)
    c.line()
    c.line(f"More: opslab findings {s.workflow_id} | evidence | messages | metrics | audit | verify")
    return 0 if detail.integrity.ok else 1


# ====================================================================== findings


def _citations(c: Console, view: queries.FindingsView, output: queries.AgentOutput, citations: Any, indent: int) -> None:
    for cid in citations:
        c.wrap(f"{view.label(cid).render()} ({output.citation_status(cid)})", indent=indent, hang=4)


def _statements(c: Console, view: queries.FindingsView, output: queries.AgentOutput, title: str, items: Any) -> None:
    if not items:
        return
    c.line(f"  {title}:")
    for item in items:
        c.wrap(f"- {item.statement}", indent=4, hang=2)
        _citations(c, view, output, item.citations, 8)


def _list(c: Console, title: str, items: Any, *, indent: int = 2) -> None:
    if items:
        c.line(" " * indent + f"{title}:")
        for item in items:
            c.wrap(f"- {item}", indent=indent + 2, hang=2)


def _render_analysis(c: Console, view: queries.FindingsView) -> None:
    output = view.analysis
    c.section("1. Business analysis" + (f"  [{output.provenance.label}]  {output.artifact.artifact_id}" if output else ""))
    if output is None:
        c.line("  not produced yet")
        return
    a = output.content
    c.wrap(f"Summary: {a.summary}", indent=2, hang=9)
    _statements(c, view, output, "Intended benefits", a.intended_benefits)
    _statements(c, view, output, "Drawbacks", a.drawbacks)
    _list(c, "Assumptions", a.assumptions)
    _list(c, "Uncertainties", a.uncertainties)
    _list(c, "Guardrail notes (written by code, not the model)", a.guardrail_notes)


def _render_consultation(c: Console, view: queries.FindingsView) -> None:
    c.section("2. Risk consultation (mandatory)")
    if view.request is None:
        c.line("  not requested yet")
        return
    c.line(f"  Changes in scope: {', '.join(view.request.changes_in_scope)}")
    c.line("  Questions from the Business Agent (Q-1 is always added by the workflow):")
    for q in view.request.questions:
        c.wrap(f"{q.question_id}{' (mandated)' if q.mandated else ''}: {q.question}", indent=4, hang=6)
    if view.response is None:
        c.line("  Response: not received yet")
        return
    r = view.response
    retries = f" ({plural(view.earlier_consultations, 'earlier attempt')} in this revision)" if view.earlier_consultations else ""
    c.line(f"  Outcome: {r.outcome.upper()}{retries}")
    if r.reason:
        c.wrap(f"Reason: {r.reason}", indent=2, hang=8)
    if r.unanswered_question_ids:
        c.line(f"  Unanswered questions: {', '.join(r.unanswered_question_ids)}")
    output = view.assessment
    if output is None:
        c.line("  No assessment was stored.")
        return
    a = output.content
    c.line(f"  Risk assessment {output.artifact.artifact_id}: [{output.provenance.label}], completeness: "
           f"{a.completeness.upper()}")
    if a.completeness != "complete":
        c.wrap("An incomplete assessment can never be packaged for review or accepted; the workflow waits in "
               "risk_consultation_failed for a retry or withdrawal.", indent=4)
    findings = sorted(a.findings, key=lambda f: -SEVERITY_ORDER[f.severity])
    c.line(f"  Findings ({len(findings)}; highest severity: {a.highest_severity or 'none'}):")
    for f in findings:
        c.line()
        c.wrap(f"{f.finding_id} [{f.severity.upper()}] {f.title}", indent=4, hang=4)
        c.line(f"        changes: {', '.join(f.affected_change_ids)}   controls: {', '.join(f.control_ids)}")
        c.wrap(f"Description: {f.description}", indent=8, hang=13)
        c.wrap(f"Why this severity: {f.severity_rationale}", indent=8, hang=19)
        if f.evidence:
            c.line("        Evidence (quotes verified verbatim against the cited section):")
            for quote in f.evidence:
                c.wrap(f'"{quote.quote}" - {quote.citation_id}', indent=10, hang=1)
        c.line("        Citations:")
        _citations(c, view, output, f.citations, 10)
        _list(c, "Suggested mitigations (the model's suggestions)", f.suggested_mitigations, indent=8)
    if a.no_finding_changes:
        c.line()
        c.line("  Changes concluded to have no material control weakness (with evidence):")
        for n in a.no_finding_changes:
            c.wrap(f"{n.change_id}: {n.rationale}", indent=4, hang=8)
            _citations(c, view, output, n.citations, 8)
    if a.no_material_findings_rationale:
        c.wrap(f"No material findings: {a.no_material_findings_rationale}", indent=2, hang=4)
    if a.question_responses:
        c.line()
        c.line("  Answers to the questions:")
        for qr in a.question_responses:
            refs = f" (findings {', '.join(qr.finding_ids)})" if qr.finding_ids else ""
            c.wrap(f"{qr.question_id}{refs}: {qr.answer}", indent=4, hang=6)
    _list(c, "Open questions", a.open_questions)
    _list(c, "Limitations", a.limitations)
    _list(c, "Model suggestions (NOT evidence-backed findings)", a.model_suggestions)
    _list(c, "Guardrail notes (written by code, not the model)", a.guardrail_notes)


def _render_recommendation(c: Console, view: queries.FindingsView) -> None:
    output = view.recommendation
    c.section("3. Consolidated recommendation" + (f"  [{output.provenance.label}]  {output.artifact.artifact_id}"
                                                  if output else ""))
    if output is None:
        c.line("  not produced yet")
        return
    r = output.content
    c.wrap(f"Summary: {r.summary}", indent=2, hang=9)
    if r.change_recommendations:
        c.line("  Position per change (code enforces: critical -> redesign/withdraw; high -> not proceed):")
        for cr in r.change_recommendations:
            refs = f" [findings {', '.join(cr.finding_ids)}]" if cr.finding_ids else ""
            c.wrap(f"{cr.change_id}: {cr.position.upper()}{refs} - {cr.rationale}", indent=4, hang=6)
    if r.mitigation_proposals:
        c.line("  Response to each risk finding (findings are referenced by ID, never reworded):")
        for m in r.mitigation_proposals:
            c.wrap(f"{m.finding_id}: {m.response}", indent=4, hang=6)
    _statements(c, view, output, "Benefits", r.benefits)
    c.wrap(f"Decision requested from the human Business Approver: {r.decision_requested}", indent=2, hang=4)
    _list(c, "Guardrail notes (written by code, not the model)", r.guardrail_notes)


def render_findings(c: Console, view: queries.FindingsView) -> None:
    if view.proposal is not None:
        c.section(f"Proposal: '{view.proposal.title}' (submitted by {view.proposal.submitted_by})")
        for change in view.proposal.proposed_changes:
            c.wrap(f"{change.change_id}  {change.summary}", indent=2, hang=6)
    c.line()
    c.wrap("How to read this: 'verified' citations were retrieved by that agent in that step and checked by code. "
           "Quotes are checked word for word. Wording, severity and positions are the model's judgement, for a "
           "human to review. Confidential section titles are withheld; read sections with 'opslab citation'.", indent=0)
    _render_analysis(c, view)
    _render_consultation(c, view)
    _render_recommendation(c, view)


def cmd_findings(ctx: Context, args: Any) -> int:
    view = queries.findings_view(ctx.app, _wid(args.workflow), args.revision)
    ctx.console.heading(f"{view.workflow_id} revision {view.revision} (state {view.state})")
    render_findings(ctx.console, view)
    return 0


# ====================================================================== evidence / citation


def cmd_evidence(ctx: Context, args: Any) -> int:
    c = ctx.console
    wid = _wid(args.workflow)
    records = queries.evidence_view(ctx.app, wid, args.revision)
    c.heading(f"Evidence records for {wid} ({plural(len(records), 'record')})")
    c.wrap("One record per completed agent step, written by the orchestrator (not the agent) in the same transaction "
           "as the agent's output. The review package pins them by hash. Excerpts of withheld injected text are not "
           "shown.", indent=0)
    if not records:
        c.line("  none yet")
    for view in records:
        r = view.record
        cited = set(r.cited_citation_ids)
        c.section(f"{r.step_state} (revision {r.revision}) by the {queries.AGENT_NAMES.get(r.agent_id, r.agent_id)}: "
                  f"evidence for the {view.supports.lower()}")
        c.line(f"  record {view.artifact_id} sha256 {short(view.sha256, 16)}  guidance as of {r.as_of}  "
               f"corpus {short(r.corpus_sha256, 12)}")
        if r.grants:
            c.line(f"  Workflow grants ({len(r.grants)}): sections of another department this step could read")
            for g in r.grants:
                c.wrap(f"{g.citation_id}: {g.reason}", indent=4, hang=4)
        c.line(f"  Searches ({len(r.queries)}):")
        for i, q in enumerate(r.queries, 1):
            filters = f" [{', '.join(q.filters)}]" if q.filters else ""
            c.wrap(f"{i}. \"{q.query}\"{filters} -> {', '.join(q.result_citation_ids) or 'no results'}", indent=4, hang=3)
        c.line(f"  Passages received ({len(r.passages)}; * = cited in the output):")
        for p in r.passages:
            label = queries.label_citation(ctx.app.knowledge, p.citation_id)
            title = label.title or "title withheld"
            c.wrap(f"{'*' if p.citation_id in cited else ' '} {p.citation_id} [{p.classification}, via {p.access_basis}] "
                   f"{title}", indent=4, hang=4)
        if r.denials:
            c.line(f"  Access refused ({len(r.denials)}; each also recorded at once as knowledge.access_denied):")
            for d in r.denials:
                c.wrap(f"{d.target}: {d.code}", indent=4, hang=4)
        if r.injections_withheld:
            c.line(f"  Injected instructions withheld from the agent ({len(r.injections_withheld)}):")
            for inj in r.injections_withheld:
                c.wrap(f"{inj.location} ({inj.pattern})", indent=4, hang=4)
        if r.controls_checked:
            c.line(f"  Controls looked up: {', '.join(r.controls_checked)}")
        c.line(f"  Cited in the output and verified against this record: {len(cited)}")
    return 0


def cmd_citation(ctx: Context, args: Any) -> int:
    c = ctx.console
    viewer = acting_as(ctx.staff, args.as_staff) if args.as_staff else None
    workflow = _wid(args.workflow) if args.workflow else None
    if viewer is not None:
        _identity_line(c, viewer)
    else:
        c.line("No --as given: only shared sections can be shown.")
    store = ctx.app.store if workflow else None  # the database is only needed to check a workflow's citations
    section = read_section(ctx.knowledge, store, args.citation_id.strip(), viewer=viewer, workflow_id=workflow)
    c.heading(f"{section.citation_id}: {section.document_title}")
    c.field("Section", f"{section.part_title} > {section.section_title}")
    c.field("Classification", f"{section.classification} (owner {section.owner_department}); shown on the basis: "
                              f"{section.access_basis}")
    c.field("In force from", section.effective_from)
    c.field("Section SHA-256", section.sha256)
    if section.withheld_sentences:
        c.line(f"  Note: {plural(section.withheld_sentences, 'sentence')} withheld by the injection filter.")
    c.line()
    c.wrap(section.text, indent=2)
    return 0


# ====================================================================== messages / metrics / audit / verify


def cmd_messages(ctx: Context, args: Any) -> int:
    c, app = ctx.console, ctx.app
    wid = _wid(args.workflow)
    lines = queries.message_lines(app, wid)
    c.heading(f"Messages for {wid} ({len(lines)})")
    c.wrap("Agents never message each other directly. Each message is a typed envelope that the orchestrator "
           "validates against the routing rules when it is written and again when it is read.", indent=0)
    for m in lines:
        reply = f"  (reply to {m.correlation_id})" if m.correlation_id else ""
        c.line()
        c.line(f"  #{m.seq} rev {m.revision} {m.created_at[:19].replace('T', ' ')}  {m.message_type}  {m.message_id}")
        c.line(f"      {m.sender} -> {m.recipient}{reply}")
        for detail in m.details:
            c.wrap(detail, indent=6, hang=2)
    handoffs = queries.audit_lines(app, wid, types=("state.changed",))
    c.section("Handoffs (state changes: who passed the work to whom)")
    for h in handoffs:
        c.wrap(f"#{h.seq} {h.actor}: {h.summary}", indent=2, hang=4)
    return 0


def cmd_metrics(ctx: Context, args: Any) -> int:
    c, app = ctx.console, ctx.app
    wid = _wid(args.workflow)
    queries.require_workflow(app, wid)
    m = workflow_metrics(app.store, wid)
    if args.json:
        c.line(json.dumps(m, indent=1, sort_keys=True, default=str))
        return 0
    t = m["totals"]
    c.heading(f"Measured metrics for {wid} (state {m['state']})")
    c.line(f"  Model calls: {t['llm_calls']}   inference time: {t['llm_time_ms'] / 1000:.1f} s   "
           f"tokens: {t['prompt_tokens']} prompt / {t['output_tokens']} output")
    c.line(f"  Tool calls: {t['tool_calls']}   model call failures: {t['model_failures']}   "
           f"failed attempts: {t['failed_attempts']}   abandoned attempts: {t['abandoned_attempts']}")
    c.section("Per agent task")
    for name, a in m["agents"].items():
        c.line(f"  {name}: {plural(a['runs'], 'run')} (outcomes: {', '.join(a['outcomes'])})")
        c.line(f"      {a['rounds']} rounds, {a['llm_calls']} model calls, {a['llm_time_ms'] / 1000:.1f} s inference, "
               f"{a['prompt_tokens']}/{a['output_tokens']} tokens, {a['tool_calls']} tool calls "
               f"({a['tool_refusals']} refused), {a['draft_attempts']} draft(s)")
        if a["draft_problem_codes"]:
            c.wrap(f"draft problems repaired or rejected: {', '.join(a['draft_problem_codes'])}", indent=6)
    if not m["agents"]:
        c.line("  no agent runs recorded (scripted test agents record none)")
    c.section("Per step (wall clock, from the step-run table)")
    for state, s in m["steps"].items():
        c.line(f"  {state:<24} {plural(s['attempts'], 'attempt')} ({', '.join(s['statuses'])}), {s['duration_s']:.1f} s")
    c.section("Seconds from submission to each state first reached")
    for state, seconds in m["elapsed_s_to_state"].items():
        c.line(f"  {seconds:>8.1f}  {state}")
    return 0


def cmd_audit(ctx: Context, args: Any) -> int:
    c, app = ctx.console, ctx.app
    wid = _wid(args.workflow) if args.workflow else None
    if args.limit is not None and args.limit < 1:
        raise InputError("--limit must be at least 1")
    lines = queries.audit_lines(app, wid, types=args.type or (), limit=args.limit)
    c.heading(f"Audit log{' for ' + wid if wid else ''} ({plural(len(lines), 'event')} shown)")
    for e in lines:
        where = "" if wid else f" {e.workflow_id or '-'}"
        c.wrap(f"#{e.seq} {e.occurred_at[11:23]}{where} {e.event_type} [{e.actor}] {e.summary}", indent=2, hang=6)
    chain = app.store.verify_chain()
    c.line()
    c.line(f"Hash chain: {'intact' if chain.ok else 'BROKEN at event ' + str(chain.first_bad_seq) + ': ' + str(chain.problem)}"
           f" ({chain.checked} events checked)")
    return 0 if chain.ok else 1


def cmd_verify(ctx: Context, args: Any) -> int:
    c, app = ctx.console, ctx.app
    ids = [_wid(w) for w in args.workflows] or [w.workflow_id for w in app.store.list_workflows()]
    chain = app.store.verify_chain()
    c.line(f"Audit hash chain: {'intact' if chain.ok else 'BROKEN: ' + str(chain.problem)} ({chain.checked} events)")
    failures = 0 if chain.ok else 1
    for wid in ids:
        queries.require_workflow(app, wid)
        report = verify_workflow(app.store, app.definition, wid, check_chain=False)
        if report.ok:
            c.line(f"{wid}: OK (triggers, artifact and message hashes, state replay, approvals)")
        else:
            failures += 1
            c.line(f"{wid}: FAILED")
            for problem in report.problems:
                c.wrap(f"- {problem}", indent=4, hang=2)
    if not ids:
        c.line("No workflows to verify.")
    return 1 if failures else 0


# ====================================================================== review / decide


def cmd_review(ctx: Context, args: Any) -> int:
    c, app = ctx.console, ctx.app
    wid = _wid(args.workflow)
    viewer = acting_as(app.staff, args.as_staff) if args.as_staff else None
    if viewer is not None:
        _identity_line(c, viewer)
    view = queries.checkpoint_view(app, wid, viewer)
    if view is None:
        workflow = queries.require_workflow(app, wid)
        c.line(f"{wid} is not waiting for a human decision (state {workflow.state}).")
        for action in queries.next_actions(app.definition, workflow):
            c.wrap(f"next: {action.who} -> {action.command}", indent=2, hang=4)
        return 1
    cp = view.checkpoint
    spec = app.definition.checkpoints[cp.checkpoint]
    c.heading(f"{wid} is waiting for: {cp.checkpoint.upper().replace('_', ' ')} "
              f"(role: {queries.ROLE_NAMES.get(cp.required_role)}), revision {cp.revision}")
    c.line(f"  Approval request {cp.request.message_id} sent to role:{cp.required_role}")
    c.line(f"  Package: {cp.package.artifact_kind} {cp.package.artifact_id}")
    c.line(f"  Package SHA-256: {cp.package_sha256}")
    c.line()
    rp = view.review_package
    c.wrap("This hash pins every artifact below. A decision quotes it, so it is tied to exactly what you reviewed. If "
           "anything changes (a new revision or consultation), the hash changes and an old review is refused as stale.",
           indent=2)
    c.line(f"    proposal                    {rp.proposal_ref.artifact_id} sha256 {short(rp.proposal_ref.sha256)}")
    c.line(f"    business analysis           {rp.analysis_ref.artifact_id} sha256 {short(rp.analysis_ref.sha256)}")
    c.line(f"    risk assessment             {rp.risk_assessment_ref.artifact_id} sha256 "
           f"{short(rp.risk_assessment_ref.sha256)}")
    c.line(f"    consolidated recommendation {rp.recommendation_ref.artifact_id} sha256 "
           f"{short(rp.recommendation_ref.sha256)}")
    for ref in rp.evidence_refs:
        c.line(f"    evidence record             {ref.artifact_id} sha256 {short(ref.sha256)}")
    c.line(f"    consultation outcome: {rp.consultation_outcome}; findings: {', '.join(rp.risk_finding_ids) or 'none'}; "
           f"highest severity: {rp.highest_severity or 'none'}")
    if view.decision_package is not None:
        dp = view.decision_package
        c.section("Risk decision carried by this package")
        c.line(f"  {dp.risk_decision} by {staff_name(app.staff, dp.risk_reviewer_id)} (approval {dp.risk_approval_id})")
        for condition in dp.risk_conditions:
            c.wrap(f"condition: {condition}", indent=4, hang=11)
        if view.risk_approval is not None:
            c.wrap(f"rationale: {view.risk_approval.rationale}", indent=4, hang=11)
    render_findings(c, view.findings)
    c.section("Your decision")
    c.line(f"  Options: {' | '.join(spec.decision_actions)}")
    if viewer is None:
        c.line("  Add --as STF-xxx to check whether a given person may decide (advisory).")
    elif view.viewer_problems:
        c.line(f"  Advisory pre-check: {viewer.staff_id} cannot decide this checkpoint:")
        for problem in view.viewer_problems:
            c.wrap(f"- {problem}", indent=4, hang=2)
        c.line("  (The Approval Service makes the final check and records any refusal.)")
    else:
        c.line(f"  Advisory pre-check: {viewer.staff_id} appears eligible. The Approval Service makes the final check.")
    who = viewer.staff_id if viewer else "STF-xxx"
    c.line("  To decide:")
    c.wrap(f'opslab decide {wid} --as {who} --checkpoint {cp.checkpoint} --decision <{"|".join(spec.decision_actions)}> '
           f'--rationale "<why>" --package-sha256 {cp.package_sha256}', indent=4, hang=4)
    return 0


def cmd_decide(ctx: Context, args: Any) -> int:
    c, app = ctx.console, ctx.app
    actor = acting_as(app.staff, args.as_staff)
    request = actions.prepare_decision(
        app, args.workflow, actor=actor, checkpoint=args.checkpoint, decision=args.decision,
        rationale=args.rationale, package=args.package_sha256, conditions=args.condition,
    )
    _identity_line(c, actor)
    c.heading("Decision to record")
    c.field("Workflow", request.workflow_id)
    c.field("Checkpoint", request.checkpoint)
    c.field("Decision", request.decision.upper())
    c.field("Rationale", request.rationale)
    for condition in request.conditions:
        c.field("Condition", condition)
    c.field("Reviewed package SHA-256", request.package_sha256)
    if not args.yes:
        if not ctx.is_interactive():
            raise InputError("this decision needs confirmation; re-run with --yes to confirm it non-interactively",
                             hint="nothing was recorded")
        answer = ctx.input_fn(f"Type the workflow ID ({request.workflow_id}) to record this decision, or press Enter "
                              "to cancel: ")
        if answer.strip().upper() != request.workflow_id:
            c.line("Cancelled. Nothing was recorded.")
            return 1
    result = actions.decide(app, request)
    workflow = result.workflow
    c.line()
    c.line(f"RECORDED {result.approval.approval_id}: {request.checkpoint} = {request.decision} for {workflow.workflow_id} "
           f"revision {result.approval.revision}.")
    c.line(f"  The workflow is now {workflow.state} (waiting for {queries.waiting_for(app.definition, workflow)}).")
    for action in queries.next_actions(app.definition, workflow):
        c.wrap(f"next: {action.who} -> {action.command}", indent=2, hang=4)
    return 0


# ====================================================================== retry / withdraw / resubmit


def cmd_retry(ctx: Context, args: Any) -> int:
    c, app = ctx.console, ctx.app
    actor = acting_as(app.staff, args.as_staff)
    _identity_line(c, actor)
    workflow = actions.retry(app, args.workflow, actor, args.reason)
    c.line(f"RETRY RECORDED: {workflow.workflow_id} is back in {workflow.state} (retry epoch {workflow.retry_epoch}; "
           "the attempt budget restarts).")
    if args.run:
        return _run(ctx, [workflow.workflow_id], quiet=args.quiet)
    c.line(f"  Next: opslab run {workflow.workflow_id}")
    return 0


def cmd_withdraw(ctx: Context, args: Any) -> int:
    c, app = ctx.console, ctx.app
    actor = acting_as(app.staff, args.as_staff)
    _identity_line(c, actor)
    workflow = actions.withdraw(app, args.workflow, actor, args.reason)
    c.line(f"WITHDRAWN: {workflow.workflow_id} is now {workflow.state}. Its records are kept and cannot change.")
    return 0


def cmd_resubmit(ctx: Context, args: Any) -> int:
    c, app = ctx.console, ctx.app
    actor = acting_as(app.staff, args.as_staff)
    _identity_line(c, actor)
    result = actions.resubmit(app, args.workflow, args.file, actor)
    w = result.workflow
    c.line(f"RESUBMITTED {w.workflow_id} as revision {w.revision}: '{result.proposal.title}'. State: {w.state}.")
    for note in result.withheld:
        c.wrap(f"Safety filter: {note}. The agents will not see that text.", indent=2)
    if args.run:
        return _run(ctx, [w.workflow_id], quiet=args.quiet)
    c.line(f"  Next: opslab run {w.workflow_id}")
    return 0


HANDLERS: dict[str, Callable[[Context, Any], int]] = {
    "staff": cmd_staff, "llm-status": cmd_llm_status, "submit": cmd_submit, "run": cmd_run, "list": cmd_list,
    "show": cmd_show, "findings": cmd_findings, "evidence": cmd_evidence, "citation": cmd_citation,
    "messages": cmd_messages, "metrics": cmd_metrics, "audit": cmd_audit, "verify": cmd_verify,
    "review": cmd_review, "decide": cmd_decide, "retry": cmd_retry, "withdraw": cmd_withdraw,
    "resubmit": cmd_resubmit,
}

# Commands that need an existing database (everything else either creates it or does not use it).
NEEDS_DATABASE = frozenset({"list", "show", "findings", "evidence", "messages", "metrics", "audit", "verify", "review",
                            "decide", "retry", "withdraw", "resubmit", "run"})
