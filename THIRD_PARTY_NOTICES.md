# Third-party notices

## Hermes3D

The optional 3D "AI Operations Centre" runs from a fork of Hermes3D:

- Upstream: <https://github.com/iamlukethedev/Hermes3D>
- Fork with this project's changes: <https://github.com/LengzaiLow/Hermes3D>, branch
  `feature/ops-lab-multi-agent`

No Hermes3D source code is included in this repository. The adapter and the gateway talk to
Hermes3D over HTTP through its Custom Runtime contract. For compatibility tests,
`insurance-multi-agent-operations-lab/tests/gateway_harness.py` contains a short Python
re-implementation of Hermes3D's `buildSyntheticAgents` (from `src/lib/runtime/custom/provider.ts`)
and the request and response shapes of its Custom Runtime provider. That file's docstring credits
Hermes3D. The file is in the MIT-licensed operations lab, and the re-implemented part is also
subject to the Hermes3D notice below. The repository's own licensing is in [LICENSE.md](LICENSE.md).

Hermes3D is distributed under the following licence:

```
MIT License

Copyright (c) 2026 Luke The Dev

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Python dependencies and the model

Python packages (Pydantic, the Ollama Python SDK, httpx, Streamlit, python-dotenv, pytest and
their dependencies) are not vendored; pip installs them from PyPI under their own licences. The
`qwen3:8b` model is not included; Ollama downloads it separately under the model's own licence.
