# Contributing to Industrial Failure Forensics AI

Thank you for following a disciplined engineering workflow. This guide keeps our repository clean, beginner-friendly, and aligned with [`docs/implementation_plan.md`](docs/implementation_plan.md).

## 1. Branching Strategy

Never commit or push feature work directly to `main`. Always branch from the latest `main`:

- `feature/issue-<N>-<short-slug>` — New feature or setup task (e.g., `feature/issue-2-python-environment`)
- `fix/issue-<N>-<short-slug>` — Bug fixes
- `docs/issue-<N>-<short-slug>` — Documentation updates
- `test/issue-<N>-<short-slug>` — Test-only improvements

- Never force-push or delete branches without explicit maintainer approval.

### Starting a New Issue
```powershell
git checkout main
git pull origin main
git checkout -b feature/issue-<N>-<short-slug>
```

## 2. Commit Message Convention

Keep commits focused on one issue using clear prefixes:
- `feat: ...` — New capability or module
- `fix: ...` — Bug fix
- `docs: ...` — Documentation updates
- `test: ...` — Tests or fixtures
- `chore: ...` — Environment, `.gitignore`, or tooling updates

## 3. Local Windows Setup & Verification Commands

Once Python 3.11 and `requirements.txt` are ready (Issue #2 onward):

```powershell
# Create virtual environment (first-time setup)
py -3.11 -m venv .venv

# Activate virtual environment in Windows PowerShell
.venv\Scripts\Activate.ps1

# Install project dependencies
pip install -r requirements.txt
```

If PowerShell blocks script activation, run Command Prompt instead and activate with `.venv\Scripts\activate.bat`.

```powershell
# Check Python syntax across source, dashboard, and tests
python -m compileall -q src dashboard tests

# Run automated tests
python -m pytest -v

# Run code quality checks
python -m ruff check .

# Launch the Streamlit dashboard (Issue #6 onward)
streamlit run dashboard/app.py
```

## 4. Pull Request Rules

Every Pull Request targeting `main` must:
1. Reference and link the issue using `Closes #<ISSUE_NUMBER>` in the PR body.
2. Follow `.github/PULL_REQUEST_TEMPLATE.md` and include exact test results.
3. Pass all GitHub Actions CI checks (`Python Compile, Lint & Pytest`).
4. Receive explicit review and approval before merging into `main`.

## 5. Data & Security Hygiene

- **Never commit** `.env`, `.streamlit/secrets.toml`, `.venv/`, `.db`/`.sqlite` files, raw private CSVs, `.joblib` model binaries, or generated PDF reports.
- Keep synthetic/demo datasets visibly labeled and separated from user-uploaded logs.
- This prototype is for learning and portfolio investigation workflows only — never claim it is certified industrial diagnostic software.
