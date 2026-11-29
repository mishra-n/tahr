"""Spectrum container.

A frozen dataclass holding wavelength, flux, sigma, and optional mask as plain numpy
arrays. The flux is assumed continuum-normalized — the legacy ``createSpectrum_COS``
pattern (``flux/continuum``, ``error/continuum``) is performed upstream by the user.

The two construction entry points are:

- :meth:`Spectrum.from_specutils` — convert a :class:`specutils.Spectrum1D`, stripping
  all astropy state to plain float64 numpy arrays.
- :meth:`Spectrum.from_arrays` — direct construction from numpy arrays.
"""

from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass, field

import numpy as np

_log = logging.getLogger(__name__)

__all__ = [
    "Spectrum",
    "air_to_vacuum",
    "vacuum_to_air",
    "fit_polynomial_continuum",
]


def _clean_sort_dedup(
    wave: np.ndarray, flux: np.ndarray, sigma: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Drop non-finite pixels, sort by wavelength, and remove exact-duplicate
    wavelengths so the grid is strictly increasing.

    The shared core of :meth:`Spectrum.from_mike_fits`, :meth:`Spectrum.concatenate`,
    and :meth:`Spectrum.from_fits_table`. On already-clean inputs the finite filter is
    a no-op, so the dedup/sort output is unchanged.
    """
    wave = np.asarray(wave, dtype=np.float64)
    flux = np.asarray(flux, dtype=np.float64)
    sigma = np.asarray(sigma, dtype=np.float64)
    good = np.isfinite(wave) & np.isfinite(flux) & np.isfinite(sigma)
    wave, flux, sigma = wave[good], flux[good], sigma[good]
    order = np.argsort(wave, kind="stable")
    wave, flux, sigma = wave[order], flux[order], sigma[order]
    keep = np.concatenate([[True], np.diff(wave) > 0])
    return wave[keep], flux[keep], sigma[keep]


def fit_polynomial_continuum(
    wave_aa: np.ndarray,
    flux: np.ndarray,
    continuum_windows,
    *,
    degree: int,
    n_iter: int = 3,
    reject_sigma: float = 3.0,
) -> np.ndarray:
    """Fit a polynomial continuum to explicit line-free wavelength windows.

    ``continuum_windows`` lists ``(lo, hi)`` wavelength ranges known to be free of the
    absorption being fit; the polynomial of order ``degree`` is fit to the flux there
    (with a light symmetric sigma-clip to drop cosmic-ray spikes) and evaluated across
    the whole ``wave_aa`` grid. This is the package home of the data-prep continuum the
    user otherwise re-writes per fit; for an in-fit continuum that is optimized jointly
    with the lines, use :func:`tahr.mosaic_from_windows` instead.

    Returns the continuum evaluated at every pixel of ``wave_aa``.
    """
    wave = np.asarray(wave_aa, dtype=np.float64)
    flux = np.asarray(flux, dtype=np.float64)
    x = wave - float(wave.mean())

    keep = np.zeros(len(wave), dtype=bool)
    for lo, hi in continuum_windows:
        keep |= (wave >= lo) & (wave <= hi)
    keep &= np.isfinite(flux)

    for _ in range(n_iter):
        if keep.sum() <= degree + 1:
            break
        coef = np.polyfit(x[keep], flux[keep], degree)
        resid = flux - np.polyval(coef, x)
        scatter = float(np.std(resid[keep]))
        if not scatter > 0.0:       # an exact fit leaves nothing to clip (and |r| < 0 would drop every pixel)
            break
        keep &= np.abs(resid) < reject_sigma * scatter

    if keep.sum() < degree + 1:
        raise ValueError(
            f"polynomial continuum needs > degree+1={degree + 1} pixels in the "
            f"continuum windows, got {int(keep.sum())}"
        )
    coef = np.polyfit(x[keep], flux[keep], degree)
    return np.polyval(coef, x)


def air_to_vacuum(wave_air_aa: np.ndarray) -> np.ndarray:
    """Convert air wavelengths (Å) to vacuum wavelengths (Å).

    Uses the Morton (1991, ApJS 77, 119) dispersion fit, valid in the
    optical/IR (≳ 2000 Å). Ground-based optical spectra (MIKE and similar) are
    reported on an air-wavelength scale, whereas the tahr line catalog and all
    UV data are vacuum — so optical wavelengths must be converted before they
    can share a grid with COS/STIS data or be compared to catalog rest
    wavelengths. The shift is ~1.7 Å (≈ 85 km/s) near 6000 Å, far larger than
    any fit tolerance, so this conversion is mandatory, not cosmetic.
    """
    wave_air = np.asarray(wave_air_aa, dtype=np.float64)
    s2 = (1e4 / wave_air) ** 2
    n = 1.0 + 6.4328e-5 + 2.94981e-2 / (146.0 - s2) + 2.5540e-4 / (41.0 - s2)
    return wave_air * n


def vacuum_to_air(wave_vac_aa: np.ndarray) -> np.ndarray:
    """Convert vacuum wavelengths (Å) to air wavelengths (Å).

    The inverse direction of :func:`air_to_vacuum`, using the Morton (2000) /
    Birch & Downs (1994) dispersion relation. Optical/IR only (≳ 2000 Å).
    """
    wave_vac = np.asarray(wave_vac_aa, dtype=np.float64)
    s2 = (1e4 / wave_vac) ** 2
    n = 1.0 + 8.34254e-5 + 2.406147e-2 / (130.0 - s2) + 1.5998e-4 / (38.9 - s2)
    return wave_vac / n


@dataclass(frozen=True)
class Spectrum:
    """Continuum-normalized 1D spectrum on a monotonically increasing wavelength grid.

    Parameters
    ----------
    wave_aa : np.ndarray
        Observed wavelengths, Å, float64, strictly increasing.
    flux : np.ndarray
        Continuum-normalized flux (dimensionless), same length as ``wave_aa``.
    sigma : np.ndarray
        Per-pixel 1σ uncertainty in the same units as ``flux``. NaN allowed for
        unknown/masked-out pixels.
    mask : np.ndarray or None
        Optional boolean array of "good" pixels (True = good). It is stored and
        checked for shape, but :func:`tahr.least_squares_fit`, :func:`tahr.mcmc_fit`
        and :func:`tahr.nested_fit` do not apply it: they use every pixel inside the
        fit windows whose ``sigma`` is finite and > 0. To keep pixels out of a fit,
        remove their velocity range from the window (:class:`tahr.Exclude` in
        :meth:`tahr.LineWindowSet.per_line`) or set their ``sigma`` to ``np.inf``
        (or NaN). The mask is read only by :func:`tahr.mosaic_from_windows` when it
        sets a continuum level from the data (``scale="local"`` with ``level="mean"``
        or ``"auto"``).
    """

    wave_aa: np.ndarray
    flux: np.ndarray
    sigma: np.ndarray
    mask: np.ndarray | None = field(default=None)

    def __post_init__(self) -> None:
        # Promote to float64 numpy without copy if already correct.
        wave = np.ascontiguousarray(self.wave_aa, dtype=np.float64)
        flux = np.ascontiguousarray(self.flux, dtype=np.float64)
        sigma = np.ascontiguousarray(self.sigma, dtype=np.float64)
        if wave.ndim != 1 or flux.ndim != 1 or sigma.ndim != 1:
            raise ValueError("wave_aa, flux, sigma must all be 1D arrays")
        if len(wave) != len(flux) or len(wave) != len(sigma):
            raise ValueError(
                f"length mismatch: wave_aa {len(wave)}, flux {len(flux)}, sigma {len(sigma)}"
            )
        # Strict monotonicity check
        if not np.all(np.diff(wave) > 0):
            raise ValueError("wave_aa is not strictly increasing")
        mask = None
        if self.mask is not None:
            mask = np.ascontiguousarray(self.mask, dtype=bool)
            if mask.shape != wave.shape:
                raise ValueError(
                    f"mask shape {mask.shape} does not match wave_aa shape {wave.shape}"
                )
        # Replace fields with cleaned/promoted versions
        object.__setattr__(self, "wave_aa", wave)
        object.__setattr__(self, "flux", flux)
        object.__setattr__(self, "sigma", sigma)
        object.__setattr__(self, "mask", mask)

    @classmethod
    def from_specutils(cls, spec_1d) -> "Spectrum":
        """Construct from a :class:`specutils.Spectrum1D` (or any object with
        ``spectral_axis`` / ``flux`` / ``uncertainty`` attributes).

        Wavelengths are converted to Å (any convertible unit accepted). Flux is taken
        dimensionless — the caller is expected to have already continuum-normalized.
        Uncertainty is read from ``uncertainty.array``; if ``uncertainty is None`` a
        warning is logged and sigma is filled with NaN.

        After this call no astropy state is retained.
        """
        from astropy import units as u

        wave_aa = np.asarray(spec_1d.spectral_axis.to(u.AA).value, dtype=np.float64)
        flux_raw = spec_1d.flux
        flux = np.asarray(flux_raw.value if hasattr(flux_raw, "value") else flux_raw, dtype=np.float64)
        unc = getattr(spec_1d, "uncertainty", None)
        if unc is None:
            warnings.warn(
                "Spectrum1D has no uncertainty; sigma will be NaN. Provide an "
                "uncertainty for meaningful fits.",
                stacklevel=2,
            )
            sigma = np.full_like(flux, np.nan)
        else:
            sigma = np.asarray(unc.array, dtype=np.float64)
        mask_attr = getattr(spec_1d, "mask", None)
        mask = None if mask_attr is None else np.asarray(mask_attr, dtype=bool)
        return cls(wave_aa=wave_aa, flux=flux, sigma=sigma, mask=mask)

    @classmethod
    def from_arrays(
        cls,
        wave_aa: np.ndarray,
        flux: np.ndarray,
        sigma: np.ndarray,
        mask: np.ndarray | None = None,
    ) -> "Spectrum":
        """Construct directly from numpy arrays. Same validation as ``__post_init__``."""
        return cls(wave_aa=wave_aa, flux=flux, sigma=sigma, mask=mask)

    @classmethod
    def from_mike_fits(
        cls,
        path: str,
        *,
        flux_column: str = "FLUX",
        air_to_vac: bool = True,
    ) -> "Spectrum":
        """Load a Magellan/MIKE 1-D échelle spectrum from a reduced FITS file.

        The MIKE pipeline writes the spectrum as a binary table in HDU 1 with
        a ``WAVELENGTH`` column (air Å, barycentric), a ``FLUX`` column (the
        flux-calibrated, order-stitched spectrum — fit this) and an ``ERROR``
        column (1σ, matched to ``FLUX``). Some reductions also carry a
        ``FLUX_FLATCORR`` variant; pass ``flux_column="FLUX_FLATCORR"`` to use
        it, but note its ``ERROR`` may not be matched.

        Pixels with non-finite wavelength/flux/error — the MIKE inter-order
        gaps, flagged as ``NaN`` — are dropped. With ``air_to_vac=True``
        (default) the air wavelengths are converted to vacuum via
        :func:`air_to_vacuum` so the spectrum can share a grid with
        vacuum-frame UV data and be compared to the vacuum line catalog.

        The returned flux is the raw, un-normalized MIKE flux; fit a local
        continuum with :class:`~tahr.ContinuumMosaic`.

        Parameters
        ----------
        path : str
            Path to the MIKE 1-D FITS file (e.g. ``..._noTell_1d.fits``).
        flux_column : str, default ``"FLUX"``
            Which flux column to read. Use ``"FLUX_FLATCORR"`` only if you
            have a matched error array for it.
        air_to_vac : bool, default True
            Convert the air wavelength scale to vacuum.
        """
        from astropy.io import fits

        with fits.open(path) as hdul:
            data = hdul[1].data
            wave = np.asarray(data["WAVELENGTH"], dtype=np.float64)
            flux = np.asarray(data[flux_column], dtype=np.float64)
            sigma = np.asarray(data["ERROR"], dtype=np.float64)

        if air_to_vac:
            wave = air_to_vacuum(wave)

        wave, flux, sigma = _clean_sort_dedup(wave, flux, sigma)
        return cls(wave_aa=wave, flux=flux, sigma=sigma)

    @classmethod
    def from_fits_table(
        cls,
        path: str,
        *,
        wave_column: str = "wave",
        flux_column: str = "flux",
        error_column: str = "error",
        continuum_column: str | None = None,
        hdu: int | str = 1,
    ) -> "Spectrum":
        """Load a spectrum from a FITS binary table (the HST/COS ``output.fits`` pattern).

        Reads the named wave/flux/error columns, then sorts, de-duplicates exact-
        duplicate wavelengths, and drops non-finite pixels.

        If ``continuum_column`` is given, the flux and error are divided by it (the
        pre-normalized case — a pipeline-fitted continuum shipped alongside the data).
        If ``continuum_column`` is ``None`` the spectrum is returned **un-normalized**,
        so its continuum can be fit simultaneously with the lines via
        :func:`tahr.mosaic_from_windows` (``scale="local"``) or pre-normalized with
        :meth:`normalize_around_lines`.
        """
        from astropy.table import Table

        t = Table.read(path, hdu=hdu)
        wave = np.asarray(t[wave_column], dtype=np.float64)
        flux = np.asarray(t[flux_column], dtype=np.float64)
        sigma = np.asarray(t[error_column], dtype=np.float64)
        if continuum_column is not None:
            cont = np.asarray(t[continuum_column], dtype=np.float64)
            flux = flux / cont
            sigma = sigma / cont
        wave, flux, sigma = _clean_sort_dedup(wave, flux, sigma)
        return cls(wave_aa=wave, flux=flux, sigma=sigma)

    @classmethod
    def concatenate(cls, *spectra: "Spectrum") -> "Spectrum":
        """Merge several spectra onto one sorted, strictly-increasing grid.

        This is the tahr equivalent of the legacy ``mergeSpectrums``: it pools
        data from multiple instruments (e.g. a COS UV spectrum plus a MIKE
        optical spectrum) into a single :class:`Spectrum` so one absorber
        model can be fit jointly against all of it. Pixels are pooled, sorted
        by wavelength, and any exact-duplicate wavelength is dropped to satisfy
        the strict-monotonicity requirement.

        Each input's flux scale is preserved unchanged — a joint fit absorbs
        per-instrument continuum differences through the continuum model (and
        the per-pixel σ weighting makes the absolute flux scale irrelevant to
        the χ²), so no cross-instrument renormalization happens here.
        """
        if not spectra:
            raise ValueError("concatenate requires at least one Spectrum")
        wave = np.concatenate([s.wave_aa for s in spectra])
        flux = np.concatenate([s.flux for s in spectra])
        sigma = np.concatenate([s.sigma for s in spectra])
        wave, flux, sigma = _clean_sort_dedup(wave, flux, sigma)
        return cls(wave_aa=wave, flux=flux, sigma=sigma)

    def normalize_around_lines(
        self,
        tempnames,
        z: float,
        *,
        pad_kms: float = 300.0,
        exclude_half_kms: float = 200.0,
        degree: int = 2,
        n_iter: int = 3,
        reject_sigma: float = 3.0,
        catalog=None,
    ) -> "Spectrum":
        """Line-driven polynomial continuum normalization — no hand-typed wavelengths.

        For raw (un-normalized) data where you'd rather pre-normalize than fit the
        continuum jointly. The observed line centers are looked up from the catalog
        (``λ_obs = λ_rest · (1 + z)``), so the caller never specifies a wavelength
        range. For each line a local region of half-width ``pad_kms`` (km/s) is taken;
        lines whose regions overlap are clustered and normalized together. Within each
        cluster the continuum is fit (:func:`fit_polynomial_continuum`, order ``degree``,
        sigma-clipped) to the pixels **outside** ±``exclude_half_kms`` of every line —
        i.e. the line-free wings — and the flux/σ are divided by it.

        Returns a new :class:`Spectrum` restricted to the line clusters (the analogue of
        slicing each échelle order to its doublet, done automatically). Pixels far from
        any line are dropped — they carry no fit information.
        """
        from ._constants import C_KMS
        from .windows import _subtract_ranges

        if catalog is None:
            from .atomic import CATALOG as catalog

        centers = sorted(float(catalog.lookup(t).lam0_aa) * (1.0 + z) for t in tempnames)
        if not centers:
            raise ValueError("tempnames is empty")

        pad = pad_kms / C_KMS
        # Per-line padded wavelength intervals, then cluster overlapping ones.
        intervals = [(c * (1.0 - pad), c * (1.0 + pad), c) for c in centers]
        clusters: list[list[tuple[float, float, float]]] = [[intervals[0]]]
        for lo, hi, c in intervals[1:]:
            if lo <= clusters[-1][-1][1]:
                clusters[-1].append((lo, hi, c))
            else:
                clusters.append([(lo, hi, c)])

        exch = exclude_half_kms / C_KMS
        out_w: list[np.ndarray] = []
        out_f: list[np.ndarray] = []
        out_s: list[np.ndarray] = []
        for cl in clusters:
            c_lo = min(iv[0] for iv in cl)
            c_hi = max(iv[1] for iv in cl)
            m = (self.wave_aa >= c_lo) & (self.wave_aa <= c_hi)
            if not m.any():
                continue
            w, fl, sg = self.wave_aa[m], self.flux[m], self.sigma[m]
            excludes = [(c * (1.0 - exch), c * (1.0 + exch)) for _, _, c in cl]
            cont_windows = _subtract_ranges((c_lo, c_hi), excludes)
            if not cont_windows:
                raise ValueError(
                    "no line-free continuum pixels in a cluster; increase pad_kms or "
                    "decrease exclude_half_kms"
                )
            cont = fit_polynomial_continuum(
                w, fl, cont_windows, degree=degree, n_iter=n_iter, reject_sigma=reject_sigma
            )
            out_w.append(w)
            out_f.append(fl / cont)
            out_s.append(sg / cont)

        if not out_w:
            raise ValueError("no spectrum pixels fell within any line cluster")
        wave = np.concatenate(out_w)
        flux = np.concatenate(out_f)
        sigma = np.concatenate(out_s)
        wave, flux, sigma = _clean_sort_dedup(wave, flux, sigma)
        return Spectrum(wave_aa=wave, flux=flux, sigma=sigma)

    def __len__(self) -> int:
        return len(self.wave_aa)
