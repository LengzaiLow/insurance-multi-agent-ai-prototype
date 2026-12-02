"""Risk assessment evaluation (M7): measuring the Risk Agent, never part of it.

This package measures the production Risk & Compliance Agent against human-reviewed
reference assessments. It reports four things separately and never combines them:

1. software correctness and policy enforcement (the pytest suite; observed safeguards);
2. assessment correctness against approved reference assessments;
3. local-model reliability, repeatability and inference cost;
4. human-review decisions and operational consequences (recorded decisions kept apart
   from decisions inferred by the evaluation rubric).

Boundaries, enforced by tests:

* no production package (agents, llm, knowledge, workflows, app, portals, gateway, cli,
  store, contracts) imports ``ops_lab.evaluation``;
* reference assessments live in ``data/evaluation/``, outside the knowledge base folder,
  so retrieval can never load them, and the experiment runner never reads them;
* experiment results, transcripts and scratch databases go under ``var/`` (git-ignored).
"""
