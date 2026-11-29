"""Compile-once batched conversions of a sampled chain (y -> axis -> raw).

The windowed controller converts the post-burn chain after EVERY window (the
per-window checkpoint and the merged-chain convergence judgement). That chain
grows every window, and both ``jax.jit(jax.vmap(f))`` and an un-jitted
``jax.vmap(f)`` compile a new XLA executable for every new input shape. Each
executable holds its own LLVM JIT code mappings, which are never released while
the cache holds it. A long run on a large model (136 params, 274 walkers) aborted
this way after 78 windows with ``LLVM ERROR: Unable to allocate section memory``:
the kernel's ``vm.max_map_count`` (65530 by default on Linux) was exhausted while
~60 GB of RAM was still free.

:class:`RowMap` traces ``vmap(fn)`` ONCE at a fixed chunk shape and applies it to
any number of rows chunk by chunk (the last chunk is padded with copies of its
last row, then sliced off). The rows are independent, so chunking changes no
bits (tested). ``mode`` reproduces the arithmetic of the plain call each site would
otherwise make, exactly:

- ``"jit"``: one fused XLA program, bit-identical to ``jax.jit(jax.vmap(fn))``.
- ``"eager"``: the traced jaxpr is replayed primitive by primitive, which is
  exactly what an un-jitted ``jax.vmap(fn)(rows)`` executes, so it is
  bit-identical to it. Every primitive keeps fixed params across calls, so each
  op compiles once. A plain eager vmap re-traces the ordered transform's
  ``lax.scan`` body (a new closure on every call) and so recompiles it on every
  call, even at a fixed shape.

The two modes are NOT interchangeable: fusion lets XLA contract mul+add into an
FMA, so y->x differs by up to 1 ulp. raw differs by up to ~1e-8 relative because
the bounded-logit pre-image is ill-conditioned near the bounds. That is why each
call site in :func:`tahr.mcmc.mcmc_fit` uses the mode that matches the plain vmap
call it replaces.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from jax.extend.core import jaxpr_as_fun

__all__ = ["RowMap", "CHUNK_ELEMENTS"]

# Default chunk = CHUNK_ELEMENTS // n rows (2^21 float64 = 16 MB per array; 15 420 rows at
# 136 params). The eager replay dispatches every primitive once per chunk, and chunks this
# large also keep XLA's intra-op threading: measured on a 2x10^6-row, 8-param chain,
# 4096-row chunks took ~5.5 s against ~1-2 s for a whole-chain eager vmap, while
# 2^19-2^21-element chunks took ~2 s. Padding a short chain to one chunk costs < 0.1 s.
CHUNK_ELEMENTS = 2 ** 21


class RowMap:
    """Apply a per-row function ``fn: (n,) -> (...)`` to an ``(M, n)`` array in
    fixed-size chunks, compiling once however many different ``M`` it sees.

    ``mode="jit"`` matches ``jax.jit(jax.vmap(fn))`` bit for bit and ``mode="eager"``
    matches an un-jitted ``jax.vmap(fn)``. ``chunk`` (rows) defaults to
    ``CHUNK_ELEMENTS // n``. Returns a NumPy array of shape ``(M, ...)``.
    """

    def __init__(self, fn, n, *, mode="eager", chunk=None):
        if mode not in ("eager", "jit"):
            raise ValueError(f"mode must be 'eager' or 'jit'; got {mode!r}")
        self.n = int(n)
        if chunk is None:
            chunk = max(1, CHUNK_ELEMENTS // max(self.n, 1))
        if int(chunk) < 1:
            raise ValueError(f"chunk must be >= 1; got {chunk!r}")
        self.chunk = int(chunk)
        self.mode = mode
        # the dtype jnp.asarray gives a float64 NumPy chain (float32 if x64 is off)
        self.dtype = jax.dtypes.canonicalize_dtype(np.float64)
        batched = jax.vmap(fn)
        if mode == "jit":
            self._apply = jax.jit(batched)
        else:
            closed = jax.make_jaxpr(batched)(
                jax.ShapeDtypeStruct((self.chunk, self.n), self.dtype))
            replay = jaxpr_as_fun(closed)
            if len(closed.out_avals) != 1:
                raise ValueError("RowMap needs fn to return a single array")
            self._apply = lambda rows: replay(rows)[0]

    def __call__(self, rows) -> np.ndarray:
        rows = np.asarray(rows)
        if rows.ndim != 2 or rows.shape[1] != self.n:
            raise ValueError(f"expected rows of shape (M, {self.n}); got {rows.shape}")
        m, c = rows.shape[0], self.chunk
        out = None
        for start in range(0, max(m, 1), c):
            block = rows[start:start + c]
            k = block.shape[0]
            if k < c:
                # pad with copies of a real row (all-zero for an empty input): finite
                # values, and the padded rows' results are sliced off below
                fill = block[-1:] if k else np.zeros((1, self.n), rows.dtype)
                block = np.concatenate([block, np.repeat(fill, c - k, axis=0)], axis=0)
            res = np.asarray(self._apply(jnp.asarray(block, dtype=self.dtype)))
            if out is None:
                out = np.empty((m,) + res.shape[1:], dtype=res.dtype)
            out[start:start + k] = res[:k]
        return out
