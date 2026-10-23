"""End-to-end absorption pipeline.

The pipeline is a pure function of its parameters: ``pipeline(wavelengths_aa) →
flux``. Wavelengths are data, not parameters — pass any grid (oversampled for
plotting, downsampled for testing) without rebuilding the model.
"""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp

from .absorber import VoigtAbsorber
from .continuum import ContinuumMosaic
from .lsf import IdentityLSF, InstrumentLSF
from .waveoffset import apply_wave_offsets

__all__ = ["AbsorptionPipeline"]


class AbsorptionPipeline(eqx.Module):
    """Sum-of-absorbers Voigt model with optional continuum mosaic and LSF.

    Forward pass:

    .. code-block:: text

        λ_τ    = λ · Π_j (1 + dv_j/c)           (wave_offsets, 1 outside their range)
        tau    = Σ_i absorber_i.tau(λ_τ)
        flux_0 = exp(-tau) * continuum(λ)      (continuum = 1 if None)
        flux   = LSF(flux_0)

    ``wave_offsets`` are fitted wavelength-calibration corrections (see
    :mod:`tahr.waveoffset`). They shift only the optical depth: the continuum and
    the LSF stay on the observed wavelengths, because a wavecal error is in the
    wavelength assigned to a pixel, not in the throughput or the resolution.

    Each absorber and the continuum mosaic carries its own trainable parameters; the
    LSF is purely static. Use :func:`tahr.least_squares_fit` to fit the pipeline to a
    spectrum.
    """

    absorbers: tuple
    continuum: ContinuumMosaic | None
    lsf: InstrumentLSF | IdentityLSF
    # Declared LAST so equinox's leaf-flattening order matches the order in which
    # walk_param_specs() appends these specs. See tahr/_params.py.
    wave_offsets: tuple = ()

    def __call__(self, wavelengths_aa: jax.Array) -> jax.Array:
        wave_tau = apply_wave_offsets(wavelengths_aa, self.wave_offsets)
        tau = jnp.zeros_like(wave_tau)
        for a in self.absorbers:
            tau = tau + a.tau(wave_tau)
        if self.continuum is not None:
            cont = self.continuum(wavelengths_aa)
        else:
            cont = jnp.ones_like(wavelengths_aa)
        flux = jnp.exp(-tau) * cont
        return self.lsf(flux)

    def _call_chunked(self, wavelengths_aa: jax.Array) -> jax.Array:
        """Fast path: evaluate τ + continuum only at pixels inside an LSF chunk.

        Pixels outside any chunk default to flux = 1.0 (continuum), which is correct
        because (a) the LSF only modifies in-chunk pixels and (b) the fit windows
        are constructed to lie within chunks — so non-chunk pixels are weighted 0
        in the residuals.

        ``wavelengths_aa`` must have length equal to ``self.lsf.n_wave`` (the
        spectrum grid used to build the LSF). For evaluation on arbitrary grids
        (e.g. oversampled plotting), use :meth:`__call__` instead.
        """
        if not isinstance(self.lsf, InstrumentLSF):
            return self(wavelengths_aa)
        chunk_indices = jnp.asarray(self.lsf.chunk_indices_flat)
        wave_at_chunks = wavelengths_aa[chunk_indices]
        wave_tau = apply_wave_offsets(wave_at_chunks, self.wave_offsets)

        tau = jnp.zeros_like(wave_tau)
        for a in self.absorbers:
            tau = tau + a.tau(wave_tau)
        if self.continuum is not None:
            cont = self.continuum(wave_at_chunks)
        else:
            cont = jnp.ones_like(wave_at_chunks)
        flux_at_chunks = jnp.exp(-tau) * cont

        # Scatter into a full-length array of 1.0s. Non-chunk pixels keep that 1.0
        # default — the LSF passes them through and downstream weights them out.
        flux_full = jnp.ones_like(wavelengths_aa).at[chunk_indices].set(flux_at_chunks)
        return self.lsf(flux_full)
