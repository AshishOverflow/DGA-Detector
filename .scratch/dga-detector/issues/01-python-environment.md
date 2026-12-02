# 01: Python 3.12 project environment

**What to build:** a reproducible Python 3.12 environment for the project, so every later ticket can run code and tests. Python 3.12 is installed alongside the existing 3.7.9 (which can't run the stack). A project virtual environment holds pinned versions of pandas, scikit-learn, XGBoost, CPU-only PyTorch, tldextract, matplotlib, Streamlit and pytest. The README explains setup in a few commands. See the spec, Engineering stories 69–72, and design decision Q19.

**Blocked by:** None (can start immediately).

**Status:** ready-for-agent

- [x] Python 3.12 is available without removing or breaking Python 3.7.9
- [x] A project virtual environment exists and is ignored by git
- [x] Pinned requirements install cleanly into a fresh virtual environment, with PyTorch as the CPU-only build
- [x] The package is importable from the scripts and from tests
- [x] `pytest` runs and exits successfully (no tests yet is fine)
- [x] README has a short "Setup" section covering creating the environment and installing requirements on Windows

## Comments

- 2026-12-02: Done. Python 3.12.10 installed per-user via winget (3.7.9, 3.13 and 3.14 untouched). `.venv` from `py -3.12`, pinned `requirements.txt` (torch `2.15.0+cpu` via the PyTorch CPU extra index), `pyproject.toml` with an editable `src/` install so `dga` imports from scripts, app and tests. Verified a fresh venv installs from `requirements.txt` and `pytest` passes (3 smoke tests).
