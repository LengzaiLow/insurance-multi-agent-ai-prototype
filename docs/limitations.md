# Limitations

The prototype **does not make real insurance decisions**. It is not intended for production use
without substantial further validation, governance, security assessment and regulatory review.

## AI behaviour

- **Hallucination and misreading.** The model can invent facts, misread policy wording or
  misunderstand a proposal. Guardrails remove fabricated citations, non-verbatim quotes, unknown
  controls and decision language. They cannot detect a wrong judgement backed by real evidence.
- **Inappropriate risk classifications.** In the Risk Agent baseline, 19 of 20 assessments were
  materially wrong, through missed or inapplicable controls or under-rated severities, and all of
  them passed the production checks. Later changes have not been re-evaluated. See
  [evaluation.md](evaluation.md).
- **Incorrect policy interpretation in claims reviews.** The model often cites supporting clauses
  rather than the key cover or exclusion clause. The guardrails catch common phrasings of
  coverage conclusions, not every paraphrase.
- **Not reliably repeatable.** The same input can produce different outputs in different
  sessions, even at temperature 0 with a fixed seed. Every run is one sample.

## Data and validation

- **Synthetic, small and self-authored.** The data comprises:
  - 16 claims and three policy wordings;
  - four benchmark proposals, two of which double as the sample proposals;
  - a fictional knowledge base.

  The same author (with AI assistance) wrote the data and the system, so the measured results
  are optimistic and do not transfer to real data.
- **Draft benchmark references.** They were reviewed by the author, not by insurance or
  compliance professionals. The benchmark is not blind.
- **The control framework has gaps.** For example, no fictional control covers sharing claims data
  with third parties, so some risks cannot be measured.
- **No real-world validation.** There have been no real users, no real data and no pilot.

## Technology

- **Keyword retrieval (BM25)** misses synonyms, for example "rear-ended" versus "collision".
- **One model on one machine.** `qwen3:8b` on a consumer GPU.
  - A Risk workflow takes about one to three minutes.
  - Ollama serves one request at a time, so workflows queue.
  - Other models are untested.
- **Pattern-based safety filters** catch known phrasings, not every variation.
- **The 3D office** displays recorded events. A display state is not proof of what the backend
  did, and the office does not judge whether an AI output is correct.

## Platforms

- Tested only on **Windows 11 with Python 3.15.0**. Python 3.11 to 3.14, macOS and Linux are
  untested. The exact package versions tested are in
  [tested-dependencies.md](tested-dependencies.md).
- The launch scripts are PowerShell-only.
- The screenshots show the claims app before a later visual refresh.

## Not production software

- There is no authentication, and identities are simulated.
- There is no encryption, retention policy, backup, monitoring, scaling or incident handling.
- The services are designed for one local user and must not be exposed to a network.
- There is no certification, and no regulatory, legal or actuarial review.
