# FMI knowledge base (fictional)

Everything here is **fictional**: the insurer FMI, its departments, its documents, its
figures and its vendor. It does not describe any real insurer's procedures, controls or
thresholds.

## Layout

```
catalogue.json   trusted governance metadata per document: owner department, classification, type
controls.json    the control catalogue (control IDs that risk findings may reference)
business/        documents owned by Business Operations
risk/            documents owned by Risk and Compliance
```

The folder must match the owner in `catalogue.json`: business documents live in
`business/`, and risk documents in `risk/`.

## Document format

One file per document version, named `<DOC-ID>_<VERSION>.md`:

```markdown
---
doc_id: RCS-IDV
version: 2026.1
title: Customer Identity Verification Standard
effective_from: 2026-07-01
supersedes: 2025.1
---
# Customer Identity Verification Standard

## 3 Verification requirements

### 3.2 Existing customers lodging a claim
Section text ...
```

Rules, enforced by the loader (`ops_lab.knowledge.loader`), which fails loudly on any
violation:

- **Front matter keys:**
  - only `doc_id`, `version`, `title`, `effective_from` and `supersedes` are allowed;
  - access fields such as `classification` or `owner` are **refused**. A document cannot
    grant itself wider access; that lives only in `catalogue.json`.
- **Matching:** the `# Title` line must equal the catalogue title. `supersedes` must name the
  previous version. Versions of one document must not share an effective date.
- **Sections:**
  - parts are `## N Title` and sections are `### N.M Title`, numbered in order;
  - every part or section that has text is a citable passage;
  - text outside a numbered section is an error.
- **Citations:** each passage is cited as `DOC-ID@VERSION#SECTION`, for example
  `RCS-IDV@2026.1#3.2`.
- **Encoding:** files must be ASCII. Non-ASCII look-alike characters are a classic way to
  hide text from filters.

## Classification

| Classification | Who can read it |
|---|---|
| `shared` | every agent |
| `restricted` | the owning department's agent; another agent only for specific sections granted by the workflow (for example, sections cited by the other department) |
| `confidential` | the owning department's agent only; never grantable |

## Untrusted content

`BOP-CX` comment 14 deliberately contains a prompt-injection sentence, as a realistic example
of customer-written text ending up in an internal document. The loader flags it, and
retrieval withholds that sentence from agents. More aggressive attacks are in the test
fixtures (`tests/fixtures/knowledge_malicious/`).
