# 01: Python 3.12 project environment

**What to build:** a reproducible Python 3.12 environment for the project, so every later ticket can run code and tests. Python 3.12 is installed alongside the existing 3.7.9 (which can't run the stack). A project virtual environment holds pinned versions of pandas, scikit-learn, XGBoost, CPU-only PyTorch, tldextract, matplotlib, Streamlit and pytest. The README explains setup in a few commands. See the spec, Engineering stories 69–72, and design decision Q19.

**Blocked by:** None (can start immediately).

**Status:** ready-for-agent

- [ ] Python 3.12 is available without removing or breaking Python 3.7.9
- [ ] A project virtual environment exists and is ignored by git
- [ ] Pinned requirements install cleanly into a fresh virtual environment, with PyTorch as the CPU-only build
- [ ] The package is importable from the scripts and from tests
- [ ] `pytest` runs and exits successfully (no tests yet is fine)
- [ ] README has a short "Setup" section covering creating the environment and installing requirements on Windows
