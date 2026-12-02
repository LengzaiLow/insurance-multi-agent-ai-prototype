# Dependencies: declared, tested and untested

Three different things, kept apart:

1. **Declared requirements:** what each project asks pip for. They are version ranges, not
   pins.
2. **Exact tested versions:** what pip actually installed in the environments that passed the
   tests on 2026-11-27. For reference only.
3. **Untested:** everything else, including other Python versions and operating systems.

## 1. Declared requirements

| Project | Runtime (from `pyproject.toml`) | Development |
|---|---|---|
| Claims assistant | `pydantic>=2.7,<3`, `python-dotenv>=1.0`, `ollama>=0.6,<1`, `httpx>=0.27`, `streamlit>=1.67,<2` | `pytest>=8` (`.[dev]`) |
| Claims adapter | The claims assistant, installed in editable mode from the sibling folder (it brings the packages above) | `pytest>=8` (`requirements-dev.txt`) |
| Operations lab | `pydantic>=2.7,<3`, `ollama>=0.6,<1`, `httpx>=0.27`, `streamlit>=1.44,<2` | `pytest>=8` (`.[dev]`) |

The claims assistant and the lab declare `requires-python = ">=3.11"`. The adapter is not an
installable package; it runs on the claims assistant's environment. The optional 3D office
(Hermes3D) has its own npm dependencies, installed exactly from its `package-lock.json` with
`npm ci`.

## 2. Exact tested versions

The environments were created from a fresh clone, in the tested environment (Windows 11 Pro,
Python 3.15.0, pip 26.2.1), following [installation.md](installation.md).

- They resolved to the same version of every shared package.
- The lab does not install `python-dotenv`.
- Each project itself was installed in editable mode.

The full list is in [tested-constraints.txt](tested-constraints.txt), a pip constraints file
with 47 packages. It was generated with `pip list --format=freeze --exclude-editable`, and
contains no paths or URLs. It is optional:

```powershell
cd insurance-multi-agent-operations-lab
.venv\Scripts\python -m pip install -e ".[dev]" -c ..\docs\tested-constraints.txt
```

The direct dependencies resolved to:

| Package | Tested version |
|---|---|
| pydantic | 2.14.4 |
| ollama | 0.6.3 |
| httpx | 0.29.0 |
| streamlit | 1.67.0 |
| python-dotenv | 1.2.4 (claims assistant only) |
| pytest | 9.2.0 |

Other tools used for the checks, not project dependencies: ruff 0.17.4, and Node.js 24.21.0
with npm 11.19.0 for Hermes3D. Hermes3D's `package.json` declares no Node.js version; its
Next.js 16.1.7 requires Node.js 20.9 or later.

## 3. Untested

- **Python 3.11 to 3.14.** Allowed by the declared ranges, but never run. Some tested versions
  in the constraints file may have no wheels for older Pythons. Install without `-c` there.
- **macOS and Linux.** The Python code is written to be cross-platform, but has not been run
  there, and the `.ps1` launchers are Windows-only.
- **Other dependency versions within the declared ranges,** and other Ollama versions or models.
