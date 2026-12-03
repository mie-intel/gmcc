"""Generate golden outputs from the reference oracle (gmcc._reference).

The reference is the author's implementation vendored verbatim. Running this
once writes ``tests/data/golden.npz``, which the golden tests then assert the
public (vectorized) API reproduces. Re-run only when the reference changes:

    python tests/generate_golden.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from gmcc import _reference as ref

OUT = Path(__file__).parent / "data" / "golden.npz"


def _cases() -> dict[str, np.ndarray]:
    rng = np.random.default_rng(20260421)
    cases: dict[str, np.ndarray] = {}

    # 1. The paper's toy matrix (global mean exactly 3.0).
    cases["toy"] = np.array(
        [
            [1.0, 1.0, 1.0],
            [5.0, 5.0, 5.0],
            [1.0, 2.0, 3.0],
            [3.0, 4.0, 5.0],
        ]
    )

    # 2. Dense random, fully observed.
    cases["dense_small"] = rng.uniform(1.0, 5.0, size=(6, 8))
    cases["dense_wide"] = rng.uniform(-2.0, 2.0, size=(5, 20))

    # 3. Sparse (NaN = missing) at increasing sparsity.
    for sparsity in (0.5, 0.9, 0.95):
        m = rng.uniform(1.0, 5.0, size=(12, 15))
        drop = rng.random(m.shape) < sparsity
        m[drop] = np.nan
        # Guarantee at least one fully observed column pair exists somewhere by
        # leaving the first column observed for the first two rows.
        m[0, 0] = 1.0
        m[1, 0] = 5.0
        cases[f"sparse_{int(sparsity * 100)}"] = m

    # 4. Observed zeros mixed with values (zeros are real, not missing).
    cases["with_zeros"] = np.array(
        [
            [0.0, 1.0, 2.0, 3.0],
            [3.0, 4.0, 5.0, 0.0],
            [0.0, 0.0, 1.0, 2.0],
        ]
    )

    return cases


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    cases = _cases()
    payload: dict[str, np.ndarray] = {}
    for name, matrix in cases.items():
        mu = ref.global_mean(matrix)
        sim = ref.gmcc_similarity_matrix(matrix, mu=mu)
        payload[f"{name}__input"] = matrix
        payload[f"{name}__mu"] = np.array([mu])
        payload[f"{name}__sim"] = sim
    np.savez(OUT, **payload)
    print(f"wrote {OUT} with {len(cases)} cases")


if __name__ == "__main__":
    main()
