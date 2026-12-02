# Licensing and copyright

This repository contains parts under **different terms**. Only the parts listed as MIT-licensed
below come with a licence to reuse them. Everything else may be viewed, but carries no general
permission to use, copy, modify or redistribute it.

*This is a description of the author's intended terms, not legal advice.*

## Summary

| Part of the repository | Code | Documentation, data and images in that part |
|---|---|---|
| `insurance-multi-agent-operations-lab/` | **MIT licence**: [`insurance-multi-agent-operations-lab/LICENSE`](insurance-multi-agent-operations-lab/LICENSE), Copyright (c) 2026 Low Keng Hong | Also MIT. The licence covers the folder's "software and associated documentation files", including its synthetic data |
| `ai-insurance-claims-assistant-prototype/` | **No licence granted.** Copyright (c) 2026 Low Keng Hong. All rights reserved | Same: documentation, synthetic claims and policy wording, benchmark files and screenshots, all rights reserved |
| `hermes3d-claims-adapter/` | **No licence granted.** Copyright (c) 2026 Low Keng Hong. All rights reserved | Same |
| Repository-level files: `README.md`, `docs/`, this file, `THIRD_PARTY_NOTICES.md`, `.gitignore`, `.gitattributes` | n/a | **No licence granted.** Copyright (c) 2026 Low Keng Hong. All rights reserved, except third-party text reproduced in `THIRD_PARTY_NOTICES.md` |

The two unlicensed folders carry a short `COPYRIGHT.md` that points here.

## The MIT-licensed operations lab

- The operations lab was licensed under MIT before it became part of this repository. **That
  licence is unchanged and is not withdrawn.** Anyone may use that folder under the MIT terms.
- If you copy any of it, keep its copyright notice and the licence text, as MIT requires.
- `insurance-multi-agent-operations-lab/tests/gateway_harness.py` contains a short Python
  re-implementation of one Hermes3D function. That part is also subject to Hermes3D's MIT notice,
  which is reproduced in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
- The MIT licence covers that folder only. It does not extend to the other folders, even where
  the operations lab works together with them (for example, its gateway forwarding chat to the
  claims adapter over HTTP).
- The operations lab re-implements some designs of the claims assistant, such as its model
  client, tool loop, keyword retrieval and guardrail patterns. The lab's own implementation is
  MIT-licensed; the claims assistant's code is not.

## The parts without a licence

For the claims assistant, the claims adapter and the repository-level documentation, no licence
is granted. Without a licence, the default copyright rules apply. The author keeps those rights,
to the extent that the author holds them (see "AI-assisted content" below). In particular, no
permission is given to copy, modify, redistribute, sublicense or use that material in other
projects or products, beyond what the law allows without permission. Examples are the copyright
exceptions for fair dealing or fair use, where they apply.

**What publishing on GitHub does allow.** Section D.5, "License Grant to Other Users", of the
[GitHub Terms of Service](https://docs.github.com/en/site-policy/github-terms/github-terms-of-service)
covers a public repository:

- other GitHub users may view it and fork it;
- they receive a licence to use, display and perform it, and to reproduce it by forking,
  through GitHub's own features.

That permission is limited to the GitHub service. It is not a general licence to use, modify or
redistribute the material elsewhere. GitHub's own guide explains this in
[Licensing a repository](https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/customizing-your-repository/licensing-a-repository).

To ask for permission beyond this, contact the author through
[the author's GitHub profile](https://github.com/LengzaiLow).

## Documentation, synthetic data and screenshots

- **Documentation** follows the part of the repository it is in (see the summary table).
- **Synthetic data** (claims, policies, knowledge-base documents, proposals, staff directory,
  benchmark references) is fictional and contains no personal information. Within the
  operations lab it is MIT-licensed; in the claims assistant, no licence is granted.
- **Screenshots** in `ai-insurance-claims-assistant-prototype/docs/images/` show this project's
  own app with synthetic data. No licence is granted.
- Provenance is described in [docs/data-and-assets.md](docs/data-and-assets.md).

## Third-party material

- **Hermes3D**, Copyright (c) 2026 Luke The Dev, MIT licence. It is not included in this
  repository. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for its notice and for the one
  re-implemented function.
- **Python dependencies** are not vendored. pip installs them from PyPI under their own
  licences.
- **The `qwen3:8b` model** is not included. Ollama downloads it under the model's own licence.

Nothing in this file changes or restricts the terms of third-party material.

## AI-assisted content: an open question

Much of this repository was generated with an AI coding assistant, under the author's direction
(see "Development methodology" in the [README](README.md#development-methodology)).

- **Whether, and to what extent, copyright protects AI-generated material is unsettled.** It
  differs between countries. In some, including Australia and the United States, copyright
  depends on human authorship. So it may be that parts of this repository are not protected by
  copyright at all.
- **What is claimed.** The copyright notices above claim rights only to the extent that
  copyright exists in the material and belongs to the author.
- **What is not claimed.** No statement is made about which parts are protected.
- **No rights are taken away.** Nothing here limits anyone's use of material that is not
  protected by copyright, or the rights granted under the MIT licence.
