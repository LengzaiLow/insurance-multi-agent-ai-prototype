"""Review service: the single entry point used by the CLI, the Streamlit app and the evaluation.

    report = ReviewService(settings).review("CLM-1004", mode="llm")

LLM-assisted review:

1. Load and validate the claim (deterministic).
2. Standard policy retrieval for the claim's own policy version (deterministic; always shown
   to the officer, and the basis of the fallback report).
3. The agent investigates with tools and writes a JSON draft (local LLM).
4. Guardrails and the report builder merge everything; the status is fixed by the schema.
5. An audit record is written.

Graceful degradation: if Ollama is unavailable, times out, or the draft is unusable, the
service still returns a complete report without AI suggestions, with a safety flag saying
why. It never retries silently with a different model and never downloads anything.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from datetime import UTC, date, datetime
from typing import Literal

from claims_assistant.audit import AuditLog
from claims_assistant.claims_repository import ClaimsRepository
from claims_assistant.config import Settings
from claims_assistant.llm.agent import run_review_agent
from claims_assistant.llm.client import ChatClient, LLMError, OllamaChatClient
from claims_assistant.llm.prompts import PROMPT_VERSION
from claims_assistant.llm.tools import ReviewToolbox
from claims_assistant.policies import PolicyLibrary, PolicyNotFoundError, PolicyRetriever, policy_key_for_claim
from claims_assistant.reporting.builder import ReviewInputs, build_report
from claims_assistant.reporting.schema import ClaimReviewReport, GenerationInfo, SafetyFlag
from claims_assistant.validation import validate_claim

logger = logging.getLogger(__name__)

ReviewMode = Literal["llm", "deterministic"]


class ReviewService:
    def __init__(
        self,
        settings: Settings,
        *,
        repository: ClaimsRepository | None = None,
        library: PolicyLibrary | None = None,
        client_factory: Callable[[], ChatClient] | None = None,
        audit_log: AuditLog | None = None,
    ) -> None:
        self.settings = settings
        self.repository = repository or ClaimsRepository.from_json_file(settings.claims_data_path)
        self.library = library or PolicyLibrary.from_directory(settings.policies_dir)
        self.retriever = PolicyRetriever(self.library)
        self._client_factory = client_factory or (lambda: OllamaChatClient(settings))
        self.audit_log = audit_log if audit_log is not None else AuditLog(settings.audit_dir)

    def review(
        self, claim_id: str, *, mode: ReviewMode = "llm", as_of: date | None = None, audit: bool = True
    ) -> ClaimReviewReport:
        if mode not in ("llm", "deterministic"):
            raise ValueError(f"unknown review mode '{mode}'")
        started = datetime.now(UTC)
        as_of = as_of or date.today()
        record = self.repository.get(claim_id)  # raises for unknown or malformed IDs
        validation = validate_claim(record, as_of=as_of)
        flags: list[SafetyFlag] = []

        try:
            policy_key = policy_key_for_claim(record)
            if not self.library.has_policy(*policy_key):
                raise PolicyNotFoundError(f"no policy wording is loaded for {policy_key[0]}@{policy_key[1]}")
            standard_clauses = self.retriever.search_for_claim(record)
        except PolicyNotFoundError as exc:
            policy_key, standard_clauses = None, []
            flags.append(SafetyFlag(kind="policy_wording_unavailable", detail=str(exc)))

        generation = GenerationInfo(requested_mode=mode, mode="deterministic")
        model_clauses, draft, injection_findings = [], None, []

        if mode == "llm":
            settings = self.settings
            toolbox = ReviewToolbox(
                validation.claim_id or claim_id, repository=self.repository, library=self.library,
                as_of=as_of, max_calls=settings.max_tool_calls, retriever=self.retriever,
            )
            generation = generation.model_copy(update={
                "prompt_version": PROMPT_VERSION, "temperature": settings.ollama_temperature,
                "seed": settings.ollama_seed, "num_ctx": settings.ollama_num_ctx, "think": settings.ollama_think,
            })
            run = None
            try:
                client = self._client_factory()
                generation = generation.model_copy(update={"model": client.model})
                run = run_review_agent(client, toolbox)
            except LLMError as exc:
                logger.warning("LLM review of %s fell back to deterministic: %s", claim_id, exc)
                generation = generation.model_copy(update={"fallback_reason": str(exc)})
                flags.append(SafetyFlag(
                    kind="llm_unavailable",
                    detail=f"The local model could not be used, so this report contains no AI suggestions. {exc}",
                ))

            injection_findings = toolbox.injection_findings
            model_clauses = list(toolbox.retrieved.values())
            generation = generation.model_copy(update={
                "tool_calls": [execution.summary() for execution in toolbox.executions],
            })
            flags.extend(
                SafetyFlag(kind="tool_call_refused", location=f"tool call {e.index}", detail=f"{e.name}: {e.error}")
                for e in toolbox.executions if not e.ok
            )
            if run is not None:
                generation = generation.model_copy(update={
                    "stop_reason": run.stop_reason, "draft_attempts": run.draft_attempts,
                    "llm_calls": len(run.llm_calls), "llm_time_ms": run.total_llm_ms,
                })
                if "search_policy" not in run.tools_called():
                    flags.append(SafetyFlag(
                        kind="model_skipped_policy_search",
                        detail="The model did not search the policy; extracts come from the standard search only.",
                    ))
                if run.draft is None:
                    reason = f"model draft failed validation after {run.draft_attempts} attempt(s)"
                    generation = generation.model_copy(update={"fallback_reason": reason})
                    flags.append(SafetyFlag(
                        kind="llm_draft_invalid",
                        detail=f"{reason} ({'; '.join(run.draft_errors)}); AI suggestions were omitted.",
                    ))
                else:
                    draft = run.draft
                    generation = generation.model_copy(update={"mode": "llm_assisted"})

        report = build_report(ReviewInputs(
            record=record, validation=validation, as_of=as_of, generation=generation, policy_key=policy_key,
            model_clauses=model_clauses, standard_clauses=standard_clauses, draft=draft,
            injection_findings=injection_findings, extra_flags=flags, started=started,
        ))
        if audit:
            self.audit_log.record_review(report)
        return report

    def record_officer_review(
        self, report: ClaimReviewReport, *, reviewer: str, notes: str = "", acknowledged: bool = True
    ) -> dict:
        return self.audit_log.record_officer_review(
            report_id=report.report_id, claim_id=report.claim_id, reviewer=reviewer, notes=notes,
            acknowledged=acknowledged,
        )
