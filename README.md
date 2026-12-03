# gmcc — Global Mean-Centered Correlation

A small, dependency-light (NumPy + SciPy) implementation of **Global
Mean-Centered Correlation (GMCC)**, a variance-reduced, parameter-free
similarity measure for sparse, partially observed data.

GMCC replaces Pearson's per-entity *local* mean with a single population-level
*global* mean `μ`, estimated once over all observed values. On sparse data the
local mean is estimated from very few points and is noisy; centering on `μ`
instead reduces that baseline variance by a factor `n / N` (Theorem 1 of the
paper) while staying defined for constant profiles, where Pearson is not.

> This package **packages** the author's reference implementation. The
> mathematics is unchanged; see *Provenance* below.

## Install

```bash
pip install gmcc
```

## Quick start

```python
import numpy as np
import gmcc

# Rows are entities, columns are observations (as in numpy.corrcoef).
R = np.array(
    [
        [1.0, 1.0, 1.0],  # consistently low
        [5.0, 5.0, 5.0],  # consistently high
        [1.0, 2.0, 3.0],  # rising, below the population baseline
        [3.0, 4.0, 5.0],  # rising, at/above the population baseline
    ]
)

mu = gmcc.global_mean(R)  # 3.0 — compute once, reuse everywhere
S = gmcc.pairwise_gmcc(R)  # 4x4 similarity matrix, μ derived from R
S01 = gmcc.gmcc(R[0], R[1], global_mean=mu)  # -1.0
```

Two rising profiles that Pearson calls perfectly correlated (`+1.0`) straddle
the global baseline, so GMCC reports `-0.2` — the behaviour GMCC is designed
for.

## What counts as "observed"

GMCC never guesses whether a `0` means "zero" or "missing". You say which:

| Input | Observed entries | Missing entries |
|---|---|---|
| Dense array | everything, except `NaN` | `NaN` |
| Dense array + `mask` | where `mask` is `True` (and not `NaN`) | elsewhere |
| SciPy sparse matrix | the **stored** entries (a stored `0` is observed) | the implicit zeros |

Only attributes observed by **both** entities (the co-observation set `I_uv`)
enter a pairwise comparison.

```python
import numpy as np
import gmcc

# NaN marks a missing rating; only co-observed columns are used.
R = np.array(
    [
        [1.0, 1.0, 1.0, np.nan],
        [5.0, 5.0, 5.0, 2.0],
    ]
)
gmcc.gmcc(R[0], R[1], global_mean=3.0)  # -1.0 (4th column ignored)

# Dense data with an explicit mask (True = observed).
X = np.array([[1.0, 2.0, 0.0], [3.0, 0.0, 5.0]])
mask = np.array([[True, True, False], [True, False, True]])
gmcc.pairwise_gmcc(X, mask=mask)

# A SciPy sparse matrix: stored entries are observed.
from scipy import sparse

Xs = sparse.csr_matrix(X)
gmcc.pairwise_gmcc(Xs)
```

## API

```text
gmcc.global_mean(X, *, mask=None) -> float
gmcc.pairwise_gmcc(X, Y=None, *, mask=None, y_mask=None,
                   global_mean=None, zero_diagonal=False,
                   min_co_observations=1) -> np.ndarray
gmcc.gmcc(a, b, *, mask_a=None, mask_b=None,
          global_mean=None, min_co_observations=1) -> float
```

- `global_mean=None` derives `μ` from the observed entries of the input. Pass a
  number to reuse a precomputed `μ` (e.g. from a training split).
- A pair is `NaN` when it is undefined (a centered vector collapses to the
  origin — every observed value equals `μ`) or shares fewer than
  `min_co_observations` observed attributes.
- Results are bounded in `[-1, 1]` and symmetric.

## Provenance

The behavioural oracle in `src/gmcc/_reference.py` is vendored verbatim from the
author's reference implementation,
[`ocsmartboy/gmcc`](https://github.com/ocsmartboy/gmcc) (MIT, © 2026 Slamet
Wiyono). The vectorized `gmcc._core` used by the public API is tested to match
it to floating-point tolerance.

## Citation

If you use this software, please cite the paper:

> Wiyono, S., Adji, T. B., Nugroho, H. A., & Wibirama, S. (2026). Global
> mean-centered correlation: A variance-reduced and theoretically grounded
> similarity measure for sparse data environments. *Information Sciences*, 749,
> 123502. https://doi.org/10.1016/j.ins.2026.123502

A machine-readable citation is in [`CITATION.cff`](CITATION.cff).

## License

MIT — see [LICENSE](LICENSE).
