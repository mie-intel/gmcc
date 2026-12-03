# Contributing to gmcc

Thanks for your interest. This package **packages** the author's GMCC reference
implementation; it does not change the mathematics.

## Ground rules

- The behaviour is defined by the paper and the author's reference
  implementation (vendored in `src/gmcc/_reference.py`). Do not alter the
  mathematics. If you find a discrepancy between the reference and the paper,
  open an issue rather than silently "fixing" it.
- Keep the core dependency surface to NumPy and SciPy. `import gmcc` must not
  import LensKit or any deep-learning framework.

## Development setup

```bash
uv venv .venv && source .venv/bin/activate
uv pip install -e ".[dev]"
```

## Before opening a pull request

Run, and make green:

```bash
ruff check . && ruff format --check .
mypy
pytest
```

- Add tests for any change in behaviour, including a golden test against
  `_reference` where relevant.
- Keep public functions pure, fully type-hinted, and documented with a
  NumPy-style docstring that includes a runnable example.
- Use Conventional Commits (`feat:`, `fix:`, `test:`, `docs:`, `chore:`).
- Record user-facing changes in `CHANGELOG.md`.
