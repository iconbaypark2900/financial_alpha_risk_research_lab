# Contributing

## Set up and check

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e '.[all]' 'ruff~=0.17.8'
ruff check .
python -m pytest -q
```

CI runs the same commands. A pull request is merged only when CI passes.

## Rules

- Follow the published standards listed in [docs/STANDARDS.md](docs/STANDARDS.md).
  They are enforced by the checks above, not by taste.
- Fix a finding; do not silence it. An exception needs its reason beside it.
- A bug fix comes with a test that fails without it.
- A figure in the README is regenerated with `scripts/readme_tables.py`, not typed.
- A control is never relaxed to make a result pass.
- Commit messages follow [Conventional Commits](https://www.conventionalcommits.org/en/v1.0.0/):
  `fix: ...`, `feat: ...`, `docs: ...`, `test: ...`, `chore: ...`.

## Security

Do not open a public issue for a vulnerability. See [SECURITY.md](SECURITY.md).
