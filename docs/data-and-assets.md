# Data and asset provenance

Everything in this repository was created for this project.

- **No real person, customer, claim, policy, insurer, employer document or confidential material
  is included.** None of it is copied, adapted or taken from any insurer, employer or other
  organisation.
- **"FMI" (Fictional Motor Insurer)** is invented, and so are its staff, documents, controls,
  thresholds and vendors.
- **The content was AI-assisted.** It was written with Claude Code and reviewed by the author.

| Item | Location | Origin and notes |
|---|---|---|
| Claims dataset (16 claims) | `ai-insurance-claims-assistant-prototype/data/claims/` | Synthetic; the file carries a notice. Emails use the reserved `example.com/.org/.net` domains (RFC 2606). Landline numbers are in the `(0X) 5550 xxxx` ranges that the Australian Communications and Media Authority (ACMA) sets aside for fictional use. The six mobile numbers are individual numbers from ACMA's list of fictional mobile numbers: ACMA lists specific mobile numbers, not the whole `0491 570` block. Tests enforce the email domains and the absence of real insurer names |
| Policy wordings (3) | `ai-insurance-claims-assistant-prototype/data/policies/` | Fictional FMI wording; does not reproduce or imitate any real insurer's terms. Some content is deliberately planted for testing (for example, prompt injections) |
| Claims benchmark labels, queries and results | `ai-insurance-claims-assistant-prototype/evaluation/` | Labels written for this project; results measured on 2026-11-11 |
| Knowledge base (13 documents, 17 versions), control catalogue, example queries | `insurance-multi-agent-operations-lab/data/knowledge/` | Fictional guidance for the fictional insurer; contains deliberately "confidential" fictional passages that test the leak checks |
| Sample proposals (2) and staff directory (7) | `insurance-multi-agent-operations-lab/data/` | Fictional; the staff names are invented |
| Risk benchmark: 4 development proposals, 4 draft references, manifest | `insurance-multi-agent-operations-lab/data/evaluation/` | Draft references, reviewed by the author. **The held-out cases are not published**: they are kept private so that they remain a sealed test |
| Attack fixtures | `insurance-multi-agent-operations-lab/tests/fixtures/knowledge_malicious/` | Synthetic malicious documents used by the security tests |
| Screenshots (6) | `ai-insurance-claims-assistant-prototype/docs/images/` | Captures of this project's own app showing synthetic data only, with no embedded metadata |

**Not included:**

- the `qwen3:8b` model, which Ollama downloads under its own licence;
- third-party fonts, images or datasets;
- Hermes3D source code (see [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md));
- runtime databases, audit logs and generated reports.

**Licence.** The data and assets follow the part of the repository they are in
([LICENSE.md](../LICENSE.md)). Those in the operations lab are under its MIT licence. Those in
the claims assistant (claims, policy wording, benchmark files and screenshots) carry no licence:
all rights reserved.

**Recorded hashes.** The claims evaluation of 2026-11-11 records SHA-256 hashes of the claims
data, the policy folder, the benchmark and the retrieval queries. The published files match
those hashes byte for byte. `.gitattributes` keeps every text file on LF line endings, so they
match on every platform. For that reason the claims data's own notice, and the policy folder's
README, are left exactly as they were when the evaluation ran. Their short wording ("ranges set
aside for fictional use", a disclaimer naming one insurer) is made precise by the table above
and by the repository's disclaimer.
