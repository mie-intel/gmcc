"""Pytest configuration.

The default ``pytest`` run collects ``src`` with ``--doctest-modules`` (see
``pyproject.toml``), which imports every module under ``src/gmcc``. The optional
LensKit integration (``src/gmcc/lenskit.py``) imports :mod:`lenskit` at module
load; skip collecting it when that optional dependency is absent, so the core
suite runs without it (the isolation guarantee the package promises).
"""

collect_ignore: list[str] = []

try:
    import lenskit  # noqa: F401
except ImportError:
    collect_ignore.append("src/gmcc/lenskit.py")
