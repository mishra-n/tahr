"""Line-spread function (LSF) module.

The LSF is a per-spectrum static convolution operator. Kernels are picked at
construction time from per-instrument files shipped with the package; the forward
pass simply applies each kernel to its assigned slice of the model flux array.

The single user-facing entry point is :func:`build_instrument_lsf`. Use
:class:`IdentityLSF` for a no-op (testing or when the spectrum is already at the
intrinsic resolution).
"""

from __future__ import annotations

import logging
import warnings
from importlib.resources import files
from pathlib import Path
from typing import Sequence

import equinox as eqx
import jax
import jax.lax as lax
import jax.numpy as jnp
import numpy as np
import scipy.interpolate

from ._constants import C_KMS
from .windows import LineWindowSet

# FUSE detector dispersion on NATIVE (unbinned) pixels, the grid the bundled
# FUSE_LSF.csv kernel is tabulated on. Handbook Table 2.5-2: 6.7 mA/px for the LiF
# channels, 6.2 mA/px for SiC — a 4% difference, negligible for a coadded product.
# Cross-check: the CSV's 11.15 px FWHM x 6.7 mA = 0.0747 A = 21.7 km/s at 1030 A
# (R = 13800), matching the standard 0.075 A FUSE LSF (R = 13700) to 0.4%.
FUSE_NATIVE_AA_PER_PIX = 0.0067

__all__ = [
    "InstrumentLSF",
    "IdentityLSF",
    "build_instrument_lsf",
    "build_gaussian_lsf",
    "build_mike_lsf",
    "build_hires_lsf",
    "build_xshooter_lsf",
    "build_optical_lsf",
    "combine_instrument_lsfs",
    "build_joint_lsf",
]

_log = logging.getLogger(__name__)


# ----------------------------------------------------------------------------
# File loaders for the various instrument LSF formats. All return:
#     (kernel_values: np.ndarray (n_pix,) normalized, pix_offsets: np.ndarray (n_pix,))
# Resampling to integer pixel offsets is done by the consumer if needed.
# ----------------------------------------------------------------------------


# Default COS G130M/G160M kernel boundary. Correct for a standard coadd whose G130M
# arm runs to ~1470 A. A coadd spliced somewhere else -- e.g. the HASP products for
# HE1003+0149, where the G130M segment stops at 1405.85 A -- must pass its own value,
# or the 1406-1480 A stretch is convolved with the wrong grating's kernel. Measured
# cost of getting it wrong at 1470 A: the G130M kernel is 6.98 px FWHM against G160M's
# 7.25 px, so a line comes out 0.7-1.8% too deep in normalized flux (equivalent width
# is unaffected -- convolution preserves it).
COS_GRATING_SPLIT_AA = 1480.0

# Legacy STIS grating rule, kept ONLY so configs written before ``stis_grating`` existed
# keep the code path they were validated against. It is wrong nearly everywhere it fires:
# E230M (~1574-3111 A) and G230M (~1640-3100 A) OVERLAP, so no wavelength separates them
# -- a STIS coadd is ONE grating, a property of the observation, not of lambda. Note that
# the pixel-scale reference this module ships, data/lsf/stis/stis_e230m_pixel_scale.npz, is
# ITSELF from an E230M x1d (OPT_ELEM = E230M, APERTURE = 0.2X0.2, CENWAVE = 2415) spanning
# 1984.8-2820.3 A -- i.e. the only regime in which the STIS stretch ratio is interpolated
# rather than extrapolated is precisely the one this rule calls G230M. Pass
# ``stis_grating=`` to state which grating the data actually is.
STIS_GRATING_SPLIT_AA = 2800.0


def _load_cos_kernel(grating: str, central_aa: int, lp: int) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """Load a COS LSF file and return (structured table, pix_offsets, column_aas).

    Returns
    -------
    table : structured ndarray
        The raw .npy contents.
    pix_offsets : ndarray
        Integer pixel offsets from the file's ``pix`` column.
    column_aas : list of int
        The wavelength values represented by each non-pix column.
    """
    if lp == 1:
        # LP1 files cover the full grating range in one file, with coarse 50 Å steps
        fname = f"{grating}_lp1.npy"
    else:
        fname = f"fuv_{grating}_{central_aa}_lsf.npy"
    path = files(f"tahr.data.lsf.cos.lp{lp}") / fname
    with path.open("rb") as fh:
        table = np.load(fh, allow_pickle=False)
    pix_offsets = np.asarray(table["pix"], dtype=np.int64)
    column_aas = [int(n) for n in table.dtype.names if n != "pix"]
    return table, pix_offsets, column_aas


def _cos_kernel_at(grating: str, central_aa: int, lp: int, lam_obs: float) -> tuple[np.ndarray, np.ndarray]:
    """Return (kernel, pix_offsets) for COS at observed wavelength ``lam_obs``."""
    table, pix_offsets, column_aas = _load_cos_kernel(grating, central_aa, lp)
    # Pick the column whose wavelength is closest to lam_obs
    nearest_aa = min(column_aas, key=lambda c: abs(c - lam_obs))
    kernel = np.asarray(table[str(nearest_aa)], dtype=np.float64)
    return kernel, pix_offsets


def _list_cos_centrals(grating: str, lp: int) -> list[int]:
    """List the central wavelengths covered by LP files for a grating."""
    if lp == 1:
        # LP1 has a single file with all columns covering the grating range
        return []  # not used: just use the one file
    pkg_dir = Path(files(f"tahr.data.lsf.cos.lp{lp}").joinpath(""))
    centrals: list[int] = []
    prefix = f"fuv_{grating}_"
    for path in pkg_dir.glob(f"{prefix}*.npy"):
        # filename like "fuv_G130M_1300_lsf.npy"
        name = path.stem
        token = name[len(prefix):].split("_")[0]
        try:
            centrals.append(int(token))
        except ValueError:
            continue
    return sorted(centrals)


def _pick_cos_central(grating: str, lp: int, lam_obs: float) -> int:
    """Pick the LP file whose central wavelength is closest to ``lam_obs``."""
    centrals = _list_cos_centrals(grating, lp)
    if not centrals:
        # LP1 — no per-central file; use 0 as a sentinel
        return 0
    return min(centrals, key=lambda c: abs(c - lam_obs))


def _load_fuse_kernel() -> tuple[np.ndarray, np.ndarray]:
    """Return (kernel_values, pix_offsets) for FUSE on NATIVE (unbinned) detector pixels.

    The grid is symmetric, [-40, +40] (81 samples), matching the CSV's true support of
    [-40.0, +40.09]. It MUST stay odd-length and centred: ``_assemble_instrument_lsf``
    pads kernels symmetrically and ``convolve(..., mode="same")`` assumes the peak sits
    at index ``len//2``. The previous ``np.arange(-39, 41)`` gave 80 samples with the
    peak at index 39 of 80, one short of centre, which blueshifted every FUSE line by
    one pixel (~3.8 km/s on a 0.013 A/px grid).

    The kernel is on native pixels, NOT on the observed grid — callers must rescale
    with ``_resample_kernel(..., stretch=FUSE_NATIVE_AA_PER_PIX / d_lambda_obs)``.
    """
    path = files("tahr.data.lsf.fuse") / "FUSE_LSF.csv"
    data = np.loadtxt(str(path), delimiter=",")
    raw_pix = data[:, 0]
    raw_vals = data[:, 1]
    integer_pix = np.arange(-40, 41)
    kernel = np.interp(integer_pix, raw_pix, raw_vals, left=0.0, right=0.0)
    kernel = kernel / kernel.sum()
    return kernel, integer_pix


def _load_stis_kernel(grating: str, aperture: str) -> tuple[np.ndarray, np.ndarray]:
    """Return (kernel_values, pix_offsets) for STIS on the file's native (fractional) pixel grid."""
    if grating == "G230M":
        path = files("tahr.data.lsf.stis") / "STIS_G230M_LSF.txt"
        header_skip = 1
        col_names_in_file = ["52x0.1", "52x0.2", "52x0.5", "52x2.0"]
        col_aliases = ["0.1", "0.2", "0.5", "2.0"]
    elif grating == "E230M":
        path = files("tahr.data.lsf.stis") / "STIS_E230M_LSF.txt"
        header_skip = 2
        col_names_in_file = ["0.1x0.03", "0.2x0.06", "0.2x0.2", "6x0.2"]
        col_aliases = col_names_in_file
    else:
        raise ValueError(f"unknown STIS grating {grating!r}")

    if aperture in col_aliases:
        col_idx = col_aliases.index(aperture) + 1  # +1 for pix column at 0
    elif aperture in col_names_in_file:
        col_idx = col_names_in_file.index(aperture) + 1
    else:
        raise ValueError(
            f"aperture {aperture!r} not in {grating} apertures {col_aliases}"
        )

    data = np.loadtxt(str(path), skiprows=header_skip)
    pix_offsets = data[:, 0]
    kernel = data[:, col_idx]
    return kernel, pix_offsets


# ----------------------------------------------------------------------------
# STIS pixel-scale reference (loaded once at import).
# ----------------------------------------------------------------------------


def _load_stis_pixel_scale_reference() -> tuple[np.ndarray, np.ndarray]:
    """Load the STIS E230M pixel-scale reference bundled with the package.

    ``data/lsf/stis/stis_e230m_pixel_scale.npz`` holds, for every pair of adjacent pixels
    in every echelle order of an archival E230M/2415 (0.2X0.2) x1d spectrum, the
    wavelength midpoint and the wavelength step, sorted by wavelength.

    Returns
    -------
    wave_mid : sorted ndarray (n,) of wavelength midpoints in Å.
    scale_lsf : ndarray (n,) of d_lambda/d_pix in Å/pix at those midpoints.
    """
    try:
        path = files("tahr.data.lsf.stis") / "stis_e230m_pixel_scale.npz"
        with path.open("rb") as fh, np.load(fh, allow_pickle=False) as table:
            wave_mid = np.asarray(table["wave_mid_aa"], dtype=np.float64)
            scale_lsf = np.asarray(table["dlam_dpix_aa"], dtype=np.float64)
        return wave_mid, scale_lsf
    except Exception as exc:
        warnings.warn(
            f"could not load STIS pixel-scale reference ({exc!r}); "
            f"falling back to ratio=1.0 (no pixel-scale stretching).",
            stacklevel=2,
        )
        return np.array([100.0, 4000.0]), np.array([1.0, 1.0])


_STIS_LSF_WAVE_MID, _STIS_LSF_SCALE = _load_stis_pixel_scale_reference()


def _stis_pixel_scale_ratio_fn(
    stis_wave_aa: np.ndarray,
) -> scipy.interpolate.interp1d:
    """Build a ratio(λ) = scale_obs(λ) / scale_lsf(λ) callable.

    Parameters
    ----------
    stis_wave_aa : ndarray
        STIS-only observed wavelengths in Å. **Must be the pure STIS spectrum's
        wavelength array** — do not pass a merged COS+STIS grid, as the diff
        across the COS/STIS gap is huge (~hundreds of Å) and contaminates the
        ratio at chunks near the STIS start.

    Returns
    -------
    A ``scipy.interpolate.interp1d`` callable mapping observed wavelength → ratio.
    """
    stis_wave_aa = np.asarray(stis_wave_aa, dtype=np.float64)
    if stis_wave_aa.size < 2:
        raise ValueError("stis_wave_aa needs at least 2 pixels to compute diffs")
    scale_obs = np.diff(stis_wave_aa)
    wave_mid_obs = 0.5 * (stis_wave_aa[1:] + stis_wave_aa[:-1])
    scale_lsf_at_obs = np.interp(
        wave_mid_obs,
        _STIS_LSF_WAVE_MID,
        _STIS_LSF_SCALE,
        left=_STIS_LSF_SCALE[0],
        right=_STIS_LSF_SCALE[-1],
    )
    ratio_values = scale_obs / scale_lsf_at_obs
    return scipy.interpolate.interp1d(
        wave_mid_obs,
        ratio_values,
        kind="linear",
        bounds_error=False,
        fill_value=(float(ratio_values[0]), float(ratio_values[-1])),
    )


# ----------------------------------------------------------------------------
# LSF construction
# ----------------------------------------------------------------------------


def _resample_kernel(
    kernel: np.ndarray, pix_offsets: np.ndarray, stretch: float = 1.0
) -> np.ndarray:
    """Resample a kernel onto integer pixel offsets, optionally stretched.

    Parameters
    ----------
    kernel : (n,) ndarray
        Kernel values at ``pix_offsets`` (in LSF-native pixels).
    pix_offsets : (n,) ndarray
        Original pixel-offset coordinates in LSF-native pixels (may be fractional).
    stretch : float
        Multiplicative widening of the kernel in observed-pixel units. The output
        integer offsets span ``[-stretch * |pix_offsets|, +stretch * |pix_offsets|]``;
        the kernel value at output pixel ``i`` is the original kernel at LSF-pixel
        ``i / stretch``. For STIS, ``stretch = scale_lsf / scale_obs`` (i.e. the
        number of observed pixels per LSF pixel — typically > 1 because observed
        pixels are finer than the LSF reference pixels).

    Returns
    -------
    kernel : (m,) ndarray
        Re-sampled, sum-normalized kernel on integer observed-pixel offsets.
    """
    new_pix_low = int(np.floor(pix_offsets.min() * stretch))
    new_pix_high = int(np.ceil(pix_offsets.max() * stretch))
    integer_pix = np.arange(new_pix_low, new_pix_high + 1)
    # Evaluate the LSF kernel at LSF-pixel coordinates = integer_pix / stretch.
    lsf_coords = integer_pix / stretch
    resampled = np.interp(lsf_coords, pix_offsets, kernel, left=0.0, right=0.0)
    total = resampled.sum()
    if total > 0:
        resampled = resampled / total
    return resampled.astype(np.float64)


def _wave_to_pixel_indices(wave_aa: np.ndarray, lo_aa: float, hi_aa: float) -> tuple[int, int]:
    """Return (start_index, stop_index_exclusive) for pixels with lo_aa <= wave_aa < hi_aa."""
    start = int(np.searchsorted(wave_aa, lo_aa, side="left"))
    stop = int(np.searchsorted(wave_aa, hi_aa, side="right"))
    return start, stop


class _ChunkSpec:
    """A pixel chunk with its assigned kernel (construction-time helper)."""

    __slots__ = ("start", "stop", "kernel")

    def __init__(self, start: int, stop: int, kernel: np.ndarray) -> None:
        self.start = start
        self.stop = stop
        self.kernel = kernel


def _group_line_wavelengths(
    line_obs_aa: list[float], grouping_delta_aa: float
) -> list[list[float]]:
    """Cluster sorted observed-frame line wavelengths into groups.

    Consecutive wavelengths within ``2.5 × grouping_delta_aa`` of each other join
    the same group; a larger gap starts a new group.
    """
    threshold = 2.5 * grouping_delta_aa
    groups: list[list[float]] = [[line_obs_aa[0]]]
    for lam in line_obs_aa[1:]:
        if lam - groups[-1][-1] <= threshold:
            groups[-1].append(lam)
        else:
            groups.append([lam])
    return groups


def _build_chunks(
    spectrum_wave_aa: np.ndarray,
    windows: LineWindowSet,
    *,
    grouping_delta_aa: float,
    cos_lifetime_position: int,
    stis_aperture_g230m: str,
    stis_aperture_e230m: str,
    instrument_breakpoints_aa: tuple[float, float],
    catalog,
    stis_observed_wave_aa: np.ndarray | None = None,
    cos_grating_split_aa: float = COS_GRATING_SPLIT_AA,
    stis_grating: str | None = None,
) -> list[_ChunkSpec]:
    """Decide which pixel ranges need which kernels."""
    if len(windows) == 0:
        return []

    # Gather observed-frame line wavelengths (one per (tempname, z))
    line_obs_aa: list[float] = []
    for w in windows.windows:
        lam0 = catalog.lookup(w.tempname).lam0_aa
        line_obs_aa.append(lam0 * (1.0 + w.z))

    line_obs_aa = sorted(set(line_obs_aa))
    if not line_obs_aa:
        return []

    groups = _group_line_wavelengths(line_obs_aa, grouping_delta_aa)

    # Per-group: central wavelength, pixel range, kernel.
    fuse_max, cos_max = instrument_breakpoints_aa

    chunks: list[_ChunkSpec] = []
    warned_stis_grating = False
    needs_stis_ratio = any(g[0] >= cos_max for g in groups)
    ratio_fn = None
    if needs_stis_ratio:
        if stis_observed_wave_aa is None:
            # Fallback: subset spectrum_wave_aa to the STIS regime (above cos_max)
            # and use those pixels' diffs. This drops the spurious COS-STIS gap
            # but still depends on the user having STIS pixels in spectrum_wave_aa.
            stis_only = np.asarray(spectrum_wave_aa, dtype=np.float64)
            stis_only = stis_only[stis_only >= cos_max]
            if stis_only.size < 2:
                _log.warning(
                    "STIS chunks requested but no STIS-regime pixels found in "
                    "spectrum_wave_aa; pixel-scale ratio falls back to 1.0."
                )
            else:
                ratio_fn = _stis_pixel_scale_ratio_fn(stis_only)
        else:
            ratio_fn = _stis_pixel_scale_ratio_fn(stis_observed_wave_aa)

    for group in groups:
        lo_central = group[0] - grouping_delta_aa
        hi_central = group[-1] + grouping_delta_aa
        central = 0.5 * (lo_central + hi_central)

        # Pixel range covering this group, with 2x padding
        start_aa = group[0] - 2.0 * grouping_delta_aa
        stop_aa = group[-1] + 2.0 * grouping_delta_aa
        start, stop = _wave_to_pixel_indices(spectrum_wave_aa, start_aa, stop_aa)
        # Clamp
        start = max(0, start)
        stop = min(len(spectrum_wave_aa), stop)
        if stop <= start:
            continue

        # Pick kernel by wavelength regime
        if central < fuse_max:
            kernel, pix_offsets = _load_fuse_kernel()
            # The FUSE kernel is tabulated on NATIVE (unbinned) detector pixels, so it
            # must be rescaled to the observed grid — exactly as the STIS branch below
            # does. Without this a CalFUSE product (0.013 A/px, i.e. 2x binned) gets a
            # kernel ~2x too broad: FWHM 42 km/s, R~7100, below the handbook's
            # R = 9000-23000. With it, FWHM = 11.15 px x 6.7 mA = 0.0747 A = 21.7 km/s
            # at 1030 A, matching the standard 0.075 A FUSE LSF to 0.4%.
            seg = spectrum_wave_aa[start:stop]
            d_obs = float(np.median(np.diff(seg))) if len(seg) > 1 else 0.0
            stretch = FUSE_NATIVE_AA_PER_PIX / d_obs if d_obs > 0 else 1.0
            kernel_resampled = _resample_kernel(kernel, pix_offsets, stretch=stretch)
        elif central < cos_max:
            grating = "G130M" if central < cos_grating_split_aa else "G160M"
            lp = cos_lifetime_position
            if lp == 1:
                table, pix_offsets, column_aas = _load_cos_kernel(grating, 0, 1)
                nearest_aa = min(column_aas, key=lambda c: abs(c - central))
                kernel = np.asarray(table[str(nearest_aa)], dtype=np.float64)
            else:
                cent_file = _pick_cos_central(grating, lp, central)
                kernel, pix_offsets = _cos_kernel_at(grating, cent_file, lp, central)
            kernel_resampled = _resample_kernel(kernel, pix_offsets)
        else:
            if stis_grating is None:
                grating = "G230M" if central < STIS_GRATING_SPLIT_AA else "E230M"
                if not warned_stis_grating:
                    _log.warning(
                        "STIS chunk near %.1f A: no stis_grating given, falling back to "
                        "the legacy '< %.0f A -> G230M' rule and picking %s. A STIS coadd "
                        "is a single grating; pass stis_grating='E230M' or 'G230M'.",
                        central, STIS_GRATING_SPLIT_AA, grating,
                    )
                    warned_stis_grating = True
            else:
                grating = str(stis_grating).upper()
            aperture = stis_aperture_g230m if grating == "G230M" else stis_aperture_e230m
            kernel, pix_offsets = _load_stis_kernel(grating, aperture)
            # ratio_fn returns scale_obs / scale_lsf at λ=central. For the resampler
            # we want stretch = obs-pixels-per-LSF-pixel = scale_lsf / scale_obs = 1/ratio.
            if ratio_fn is not None:
                r = float(ratio_fn(central))
                stretch = 1.0 / r if r > 0 else 1.0
            else:
                stretch = 1.0
            kernel_resampled = _resample_kernel(kernel, pix_offsets, stretch=stretch)

        chunks.append(_ChunkSpec(start, stop, kernel_resampled))

    return chunks


def _merge_overlapping_chunks(chunks: list[_ChunkSpec]) -> list[_ChunkSpec]:
    """Merge chunks whose pixel ranges overlap. Overlapping chunks keep the kernel of
    the first (lower-wavelength) one; this matches legacy behavior for the rare
    multi-line-near-a-grating-boundary case.
    """
    if not chunks:
        return []
    chunks = sorted(chunks, key=lambda c: c.start)
    merged: list[_ChunkSpec] = [chunks[0]]
    for ch in chunks[1:]:
        last = merged[-1]
        if ch.start <= last.stop:
            merged[-1] = _ChunkSpec(last.start, max(last.stop, ch.stop), last.kernel)
        else:
            merged.append(ch)
    return merged


class IdentityLSF(eqx.Module):
    """A no-op LSF: returns flux unchanged."""

    def __call__(self, flux: jax.Array) -> jax.Array:
        return flux


class InstrumentLSF(eqx.Module):
    """A pre-computed multi-chunk LSF.

    Each (kernel, start, stop) triple convolves the corresponding pixel slice with
    its kernel. Pixels outside any chunk pass through unchanged.

    All fields are static — the LSF has no trainable parameters. Storage is nested
    tuples of plain Python numbers so equinox treats them as hashable aux data.

    ``chunk_indices_flat`` is the concatenated union of pixel indices covered by all
    chunks. It enables :meth:`AbsorptionPipeline._call_chunked` to evaluate τ and
    the continuum only at pixels that contribute to the masked fit windows — every
    other pixel can be safely defaulted to 1.0 since its model value is multiplied
    by weight 0 in the residuals.
    """

    kernels: tuple = eqx.field(static=True)  # nested tuple shape (n_chunks, max_kernel_len)
    kernel_lengths: tuple = eqx.field(static=True)
    chunk_starts: tuple = eqx.field(static=True)
    chunk_stops: tuple = eqx.field(static=True)
    n_wave: int = eqx.field(static=True)
    max_chunk_len: int = eqx.field(static=True)
    chunk_indices_flat: tuple = eqx.field(static=True)
    # Over-read tail fill for the convolution. "constant" (default) fills 1.0 — correct
    # for ≈1-normalized flux, matching legacy astropy.convolve_fft(fill_value=1). "edge"
    # replicates the last in-chunk pixel, so raw (un-normalized) flux stays at the right
    # scale at chunk edges. Both only affect chunk-edge pixels (≈2×grouping_delta from
    # any line), so the fit windows — and thus the loss — are unchanged either way.
    pad_mode: str = eqx.field(static=True, default="constant")

    def __call__(self, flux: jax.Array) -> jax.Array:
        # Convert static fields back to jax arrays.
        kernels = jnp.asarray(self.kernels)
        chunk_starts = jnp.asarray(self.chunk_starts)
        chunk_stops = jnp.asarray(self.chunk_stops)
        n_chunks = kernels.shape[0]
        if n_chunks == 0:
            return flux
        max_chunk_len = self.max_chunk_len
        max_kernel_len = kernels.shape[1]
        pad_edge = self.pad_mode == "edge"

        # ``lax.dynamic_slice`` CLAMPS an out-of-range start index, and
        # ``lax.dynamic_update_slice`` clamps it identically — so a chunk with
        # ``start + max_chunk_len > n_wave`` silently reads, convolves and writes back a
        # DIFFERENT pixel range, and its own window comes out at infinite resolution. It
        # bites whenever the reddest fit window sits within max_chunk_len pixels of the
        # end of the grid, which is common: max_chunk_len is set by the WIDEST chunk.
        # Measured on [private notes][system].py, whose Ly-alpha chunk starts
        # 2037 px from the end of a 65626-px grid against max_chunk_len = 6614: the slice
        # clamped to [59012, 65626) and convolved 1697-1721 A instead, leaving a delta at
        # 1792.268 A completely unbroadened.
        #
        # Padding the WORKING array by exactly the overrun puts every slice back in range;
        # the result is sliced off at the end. Chunks that already fit are bit-identical,
        # and `overrun` is a static Python int (chunk_starts, max_chunk_len and n_wave are
        # all static fields), so nothing extra is traced.
        overrun = max(
            0, int(max(self.chunk_starts)) + max_chunk_len - int(self.n_wave)
        )
        if overrun:
            tail_fill = flux[-1] if pad_edge else jnp.asarray(1.0, flux.dtype)
            work = jnp.concatenate([flux, jnp.broadcast_to(tail_fill, (overrun,))])
        else:
            work = flux

        def body(carry_flux, idx):
            start = chunk_starts[idx]
            stop = chunk_stops[idx]
            # Static-size slice; mask out the over-read tail so the convolution at the
            # chunk's right edge sees the continuum. "constant" -> 1.0 (legacy
            # convolve_fft fill); "edge" -> the last in-chunk pixel value (scale-correct
            # for raw flux).
            chunk = lax.dynamic_slice(carry_flux, (start,), (max_chunk_len,))
            chunk_len = stop - start
            chunk_mask = jnp.arange(max_chunk_len) < chunk_len
            fill = chunk[chunk_len - 1] if pad_edge else 1.0
            chunk = jnp.where(chunk_mask, chunk, fill)

            # The kernel is already symmetrically zero-padded so that
            # ``jax.scipy.signal.convolve(..., mode="same")`` aligns the peak at the
            # output center (no positional shift). Renormalize in case the rounded
            # max_klen makes the kernel sum slightly off 1.
            kernel = kernels[idx, :max_kernel_len]
            ksum = jnp.sum(kernel)
            kernel = jnp.where(ksum > 0, kernel / ksum, kernel)

            convolved_full = jax.scipy.signal.convolve(chunk, kernel, mode="same")

            # Restore the over-read tail (pixels past chunk_stop are written back
            # untouched), then write the corrected chunk into the carry.
            tail_orig = lax.dynamic_slice(work, (start,), (max_chunk_len,))
            corrected = jnp.where(chunk_mask, convolved_full, tail_orig)
            updated = lax.dynamic_update_slice(carry_flux, corrected, (start,))
            return updated, None

        out, _ = lax.scan(body, work, jnp.arange(n_chunks))
        return out[: flux.shape[0]] if overrun else out


def _assemble_instrument_lsf(
    chunks: list[_ChunkSpec], n_wave: int, *, pad_mode: str = "constant"
) -> "InstrumentLSF | IdentityLSF":
    """Pack a list of pixel chunks into an :class:`InstrumentLSF`.

    Shared by every LSF builder (:func:`build_instrument_lsf`,
    :func:`build_gaussian_lsf`) and by :func:`combine_instrument_lsfs`. Chunks
    are sorted and overlap-merged first, then every kernel is padded to a
    common length.

    **CRITICAL**: kernels are padded SYMMETRICALLY so the peak stays at the
    array centre. ``jax.scipy.signal.convolve(..., mode="same")`` treats the
    kernel as centred at index ``max_klen // 2``; an asymmetric pad would shift
    the convolved flux by ``(max_klen - L) // 2`` pixels — a real bug found in
    the legacy comparison (see [private notes]).
    """
    chunks = _merge_overlapping_chunks(chunks)
    if not chunks:
        return IdentityLSF()

    max_klen = max(len(ch.kernel) for ch in chunks)
    # Round up to odd so the peak can sit exactly at the centre.
    if max_klen % 2 == 0:
        max_klen += 1
    n = len(chunks)
    kernels_padded = np.zeros((n, max_klen), dtype=np.float64)
    klens = np.zeros(n, dtype=np.int64)
    starts = np.zeros(n, dtype=np.int64)
    stops = np.zeros(n, dtype=np.int64)
    for i, ch in enumerate(chunks):
        L = len(ch.kernel)
        pad_left = (max_klen - L) // 2
        kernels_padded[i, pad_left : pad_left + L] = ch.kernel
        klens[i] = L
        starts[i] = ch.start
        stops[i] = ch.stop

    max_chunk_len = int((stops - starts).max())
    chunk_indices_flat = np.concatenate(
        [np.arange(int(s), int(e)) for s, e in zip(starts, stops)]
    )

    return InstrumentLSF(
        kernels=tuple(tuple(float(x) for x in row) for row in kernels_padded),
        kernel_lengths=tuple(int(x) for x in klens),
        chunk_starts=tuple(int(x) for x in starts),
        chunk_stops=tuple(int(x) for x in stops),
        n_wave=int(n_wave),
        max_chunk_len=int(max_chunk_len),
        chunk_indices_flat=tuple(int(x) for x in chunk_indices_flat),
        pad_mode=str(pad_mode),
    )


def build_instrument_lsf(
    spectrum_wave_aa: np.ndarray,
    windows: LineWindowSet,
    *,
    grouping_delta_aa: float = 10.0,
    cos_lifetime_position: int = 4,
    stis_aperture_g230m: str = "0.5",
    stis_aperture_e230m: str = "0.2x0.2",
    instrument_breakpoints_aa: tuple[float, float] = (1100.0, 2000.0),
    cos_grating_split_aa: float = COS_GRATING_SPLIT_AA,
    stis_grating: str | None = None,
    catalog=None,
    stis_observed_wave_aa: np.ndarray | None = None,
    pad_mode: str = "constant",
) -> "InstrumentLSF | IdentityLSF":
    """Build a per-pixel LSF from the spectrum's wavelength grid and the fit windows.

    Parameters
    ----------
    spectrum_wave_aa : ndarray (n_wave,)
        Observed wavelengths from the :class:`tahr.Spectrum` to be fit. Used for
        chunk pixel-index calculation and (as a fallback) for the STIS pixel-scale
        ratio when ``stis_observed_wave_aa`` is None.
    windows : LineWindowSet
        Determines which pixel ranges need LSF (and at which wavelengths).
    grouping_delta_aa : float, default 10.0
        Pixels within ``2.5 × grouping_delta_aa`` of each other are grouped into the
        same convolution chunk.
    cos_lifetime_position : int, default 4
        Which COS lifetime position's kernels to use (1–4).
    stis_aperture_g230m, stis_aperture_e230m : str
        Aperture names for STIS gratings (used only if any STIS pixels are present).
        The two vocabularies differ -- G230M takes "0.1"/"0.2"/"0.5"/"2.0", E230M takes
        "0.1x0.03"/"0.2x0.06"/"0.2x0.2"/"6x0.2" -- so only the one matching the selected
        grating is read, and a mismatch raises in :func:`_load_stis_kernel`.
    stis_grating : {"E230M", "G230M"}, optional
        Which STIS grating the data was taken with. ``None`` (default) falls back to the
        legacy ``STIS_GRATING_SPLIT_AA`` rule and logs a warning. Unlike
        ``cos_grating_split_aa`` this is NOT a wavelength: a STIS coadd is a single
        grating, so there is nothing to split, and the two gratings' ranges overlap.
        Getting it wrong on an E230M coadd sampled at 0.0326 A/px costs ~14% in kernel
        FWHM (10.8 vs 9.5 km/s at 2055 A), not the 3x the two resolving powers suggest,
        because the pixel-scale reference that stretches the kernel is itself an E230M.
    instrument_breakpoints_aa : (float, float), default (1100., 2000.)
        Wavelengths below the first → FUSE; between the two → COS; above the second →
        STIS.
    cos_grating_split_aa : float, default 1480.0
        Boundary between the COS G130M and G160M kernels. Override it when the coadd
        being fitted hands over between the two gratings somewhere else — the kernel
        is chosen from this number alone, not from the data's dispersion, so a coadd
        spliced at (say) 1405.85 Å otherwise gets G130M kernels on G160M pixels.
    catalog : LineCatalog, optional
        Catalog for tempname → rest wavelength lookup. Defaults to module ``CATALOG``.
    stis_observed_wave_aa : ndarray, optional
        STIS-only observed wavelengths in Å, used to compute the pixel-scale ratio
        that stretches STIS LSF kernels onto the observed pixel grid. This is the
        equivalent of the legacy ``STIS_DATA_FILE`` — the *pure* STIS observation,
        not a merged COS+STIS grid (the COS/STIS gap in a merged grid produces a
        spurious 100+ Å pixel-diff that corrupts the ratio).

        If ``None`` (default) and any STIS chunks are needed, the routine subsets
        ``spectrum_wave_aa`` to wavelengths above ``instrument_breakpoints_aa[1]``
        as a fallback. Pass the pure STIS array explicitly for the cleanest result.
    """
    if catalog is None:
        from .atomic import CATALOG as _C

        catalog = _C

    chunks = _build_chunks(
        np.asarray(spectrum_wave_aa, dtype=np.float64),
        windows,
        grouping_delta_aa=grouping_delta_aa,
        cos_lifetime_position=cos_lifetime_position,
        stis_aperture_g230m=stis_aperture_g230m,
        stis_aperture_e230m=stis_aperture_e230m,
        instrument_breakpoints_aa=instrument_breakpoints_aa,
        catalog=catalog,
        stis_observed_wave_aa=stis_observed_wave_aa,
        cos_grating_split_aa=cos_grating_split_aa,
        stis_grating=stis_grating,
    )
    return _assemble_instrument_lsf(chunks, len(spectrum_wave_aa), pad_mode=pad_mode)


# ----------------------------------------------------------------------------
# Gaussian (velocity-constant) LSF — optical / cross-dispersed échelle (MIKE)
# ----------------------------------------------------------------------------

# FWHM → σ for a Gaussian: σ = FWHM / (2 √(2 ln 2)).
_FWHM_TO_SIGMA = 1.0 / 2.354820045030949


def _gaussian_kernel(sigma_pix: float) -> np.ndarray:
    """Return an odd-length, sum-normalized Gaussian kernel on integer pixels.

    ``sigma_pix`` is the Gaussian σ in spectrum-pixel units. The kernel spans
    ±⌈5σ⌉ so the truncated tails carry < 1e-6 of the area.
    """
    half = max(1, int(np.ceil(5.0 * sigma_pix)))
    x = np.arange(-half, half + 1, dtype=np.float64)
    k = np.exp(-0.5 * (x / sigma_pix) ** 2)
    return k / k.sum()


def _build_gaussian_chunks(
    spectrum_wave_aa: np.ndarray,
    windows: LineWindowSet,
    *,
    fwhm_fn,
    grouping_delta_aa: float,
    catalog,
) -> list[_ChunkSpec]:
    """Group line centres and assign each group a Gaussian kernel.

    The Gaussian is constant in velocity (a slit-limited instrumental profile);
    its width in pixels is set per chunk from the *local* wavelength sampling,
    so this is correct even on a merged grid whose optical pixel scale differs
    from the UV one. ``fwhm_fn(central_wavelength_aa) -> FWHM in km/s`` supplies
    the (possibly wavelength-dependent) instrumental FWHM per chunk.
    """
    if len(windows) == 0:
        return []
    line_obs_aa = sorted(
        {catalog.lookup(w.tempname).lam0_aa * (1.0 + w.z) for w in windows.windows}
    )
    if not line_obs_aa:
        return []

    groups = _group_line_wavelengths(line_obs_aa, grouping_delta_aa)

    chunks: list[_ChunkSpec] = []
    for group in groups:
        start_aa = group[0] - 2.0 * grouping_delta_aa
        stop_aa = group[-1] + 2.0 * grouping_delta_aa
        start, stop = _wave_to_pixel_indices(spectrum_wave_aa, start_aa, stop_aa)
        start = max(0, start)
        stop = min(len(spectrum_wave_aa), stop)
        if stop - start < 2:
            continue
        central = 0.5 * (group[0] + group[-1])
        seg = spectrum_wave_aa[start:stop]
        # Local velocity sampling (km/s/pixel) from the median pixel spacing.
        dv_pix_kms = C_KMS * float(np.median(np.diff(seg))) / central
        if dv_pix_kms <= 0:
            continue
        sigma_kms = float(fwhm_fn(central)) * _FWHM_TO_SIGMA
        sigma_pix = sigma_kms / dv_pix_kms
        chunks.append(_ChunkSpec(start, stop, _gaussian_kernel(sigma_pix)))
    return chunks


def build_gaussian_lsf(
    spectrum_wave_aa: np.ndarray,
    windows: LineWindowSet,
    *,
    fwhm_kms,
    grouping_delta_aa: float = 10.0,
    catalog=None,
    pad_mode: str = "constant",
) -> "InstrumentLSF | IdentityLSF":
    """Build a Gaussian instrument LSF for optical / échelle data (e.g. MIKE).

    Unlike :func:`build_instrument_lsf`, which picks tabulated COS/FUSE/STIS
    kernels by wavelength regime, this builds one Gaussian kernel per line
    group. The Gaussian is constant in velocity — the slit-limited profile of a
    cross-dispersed échelle spectrograph — with full width at half maximum
    ``fwhm_kms``. For Magellan/MIKE the instrument README gives FWHM ≈ 12.0
    km/s (red arm) and ≈ 9.8 km/s (blue arm).

    The kernel width in pixels is derived per chunk from the local sampling of
    ``spectrum_wave_aa``, so this is correct on a merged grid where the optical
    pixel scale differs from the UV one.

    Parameters
    ----------
    spectrum_wave_aa : ndarray (n_wave,)
        Observed wavelengths of the (possibly merged) spectrum to be fit.
    windows : LineWindowSet
        Only the optical lines to convolve — typically the MIKE windows of a
        joint fit, kept separate from the UV windows passed to
        :func:`build_instrument_lsf`.
    fwhm_kms : float or callable
        Gaussian FWHM of the instrumental profile in km/s — either a constant,
        or a callable ``central_wavelength_aa -> FWHM`` for a wavelength-
        dependent profile (e.g. the per-arm MIKE values; see
        :func:`build_mike_lsf`).
    grouping_delta_aa : float, default 10.0
        Line centres within ``2.5 ×`` this are convolved in one chunk.
    catalog : LineCatalog, optional
        tempname → rest wavelength lookup. Defaults to the module ``CATALOG``.

    Returns
    -------
    InstrumentLSF or IdentityLSF
        Built on the same ``n_wave`` as ``spectrum_wave_aa``; combine with a
        COS/STIS LSF via :func:`combine_instrument_lsfs`.
    """
    if catalog is None:
        from .atomic import CATALOG as _C

        catalog = _C
    if callable(fwhm_kms):
        fwhm_fn = fwhm_kms
    else:
        _fwhm_const = float(fwhm_kms)

        def fwhm_fn(_central_aa):
            return _fwhm_const

    wave = np.asarray(spectrum_wave_aa, dtype=np.float64)
    chunks = _build_gaussian_chunks(
        wave,
        windows,
        fwhm_fn=fwhm_fn,
        grouping_delta_aa=grouping_delta_aa,
        catalog=catalog,
    )
    return _assemble_instrument_lsf(chunks, len(wave), pad_mode=pad_mode)


def _optical_table_path(instrument: str, table: "str | Path | None") -> Path:
    """Path of an optical-spectrograph LSF table: ``table`` if given, else a file placed in the package.

    Slit-limited resolution depends on the slit, binning and night, so tahr ships no optical
    tables. A site can drop its own at ``tahr/data/lsf/<instrument>/<instrument>_lsf.csv`` to
    make it the default for that instrument.
    """
    if table is not None:
        path = Path(table).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"{instrument} LSF table not found: {path}")
        return path
    path = Path(str(files("tahr"))) / "data" / "lsf" / instrument / f"{instrument}_lsf.csv"
    if not path.is_file():
        raise FileNotFoundError(
            f"no {instrument} LSF table: pass table=<csv path> (the format is described in the "
            f"build_{instrument}_lsf docstring), or use build_gaussian_lsf with your own FWHM."
        )
    return path


def _load_mike_lsf_table(table: "str | Path | None" = None) -> list[tuple[str, float, float, float, float]]:
    """Load a per-arm Magellan/MIKE Gaussian-LSF table.

    Returns a list of ``(arm, wave_min_aa, wave_max_aa, fwhm_kms, resolution)``.
    """
    path = _optical_table_path("mike", table)
    rows: list[tuple[str, float, float, float, float]] = []
    with path.open("r") as fh:
        for raw in fh:
            line = raw.strip()
            if not line or line.startswith("#") or line.startswith("arm,"):
                continue
            arm, wlo, whi, fwhm, res = line.split(",")
            rows.append((arm.strip(), float(wlo), float(whi), float(fwhm), float(res)))
    if not rows:
        raise ValueError(f"{path} contained no data rows")
    return rows


def build_mike_lsf(
    spectrum_wave_aa: np.ndarray,
    windows: LineWindowSet,
    *,
    table: "str | Path | None" = None,
    grouping_delta_aa: float = 10.0,
    catalog=None,
    pad_mode: str = "constant",
) -> "InstrumentLSF | IdentityLSF":
    """Build a Magellan/MIKE LSF from a per-arm FWHM table.

    A convenience wrapper over :func:`build_gaussian_lsf`: the Gaussian FWHM is
    looked up per line group by observed wavelength, so one call handles a window
    set spanning both arms. A line outside both arms' coverage falls back to the
    nearest arm's FWHM.

    Parameters
    ----------
    table : path, optional
        CSV with one row per arm and the columns
        ``arm,wave_min_aa,wave_max_aa,fwhm_kms,resolution`` (``#`` comment lines and
        the header row are skipped). The slit-limited FWHM depends on the slit and
        binning, so measure it for your own setup (for example from arc lines).
        Without ``table``, a file placed at ``tahr/data/lsf/mike/mike_lsf.csv`` is used.

    See :func:`build_gaussian_lsf` for the kernel construction and the other parameters.
    """
    rows = _load_mike_lsf_table(table)

    def fwhm_fn(central_aa: float) -> float:
        for _arm, wlo, whi, fwhm, _res in rows:
            if wlo <= central_aa <= whi:
                return fwhm
        nearest = min(
            rows,
            key=lambda r: min(abs(central_aa - r[1]), abs(central_aa - r[2])),
        )
        return nearest[3]

    return build_gaussian_lsf(
        spectrum_wave_aa,
        windows,
        fwhm_kms=fwhm_fn,
        grouping_delta_aa=grouping_delta_aa,
        catalog=catalog,
        pad_mode=pad_mode,
    )


def _load_setup_lsf_table(instrument: str, table: "str | Path | None" = None) -> list[dict]:
    """Rows of a per-setup LSF table (``#`` comments skipped).

    Each row is a dict of the CSV header columns; ``wave_min_aa``, ``wave_max_aa`` and
    ``fwhm_kms`` are floats. Used by the per-setup Gaussian LSFs (HIRES, X-shooter), whose
    width depends on the night and slit, so a row is selected by its ``setup`` string.
    """
    path = _optical_table_path(instrument, table)
    with path.open("r") as fh:
        lines = [l.strip() for l in fh if l.strip() and not l.lstrip().startswith("#")]
    if len(lines) < 2:
        raise ValueError(f"{path} contained no data rows")
    cols = [c.strip() for c in lines[0].split(",")]
    rows = []
    for raw in lines[1:]:
        row = dict(zip(cols, (v.strip() for v in raw.split(","))))
        for k in ("wave_min_aa", "wave_max_aa", "fwhm_kms"):
            row[k] = float(row[k])
        rows.append(row)
    return rows


def _build_setup_lsf(
    instrument: str,
    spectrum_wave_aa: np.ndarray,
    windows: LineWindowSet,
    *,
    setup: str,
    fwhm_scale: float,
    grouping_delta_aa: float,
    catalog,
    pad_mode: str,
    table: "str | Path | None" = None,
) -> "InstrumentLSF | IdentityLSF":
    all_rows = _load_setup_lsf_table(instrument, table)
    rows = [r for r in all_rows if r["setup"] == setup]
    if not rows:
        known = sorted({r["setup"] for r in all_rows})
        raise ValueError(f"{instrument} LSF: unknown setup {setup!r}; known: {known}")

    def fwhm_fn(central_aa: float) -> float:
        # a line between two CCDs / outside the table takes the nearest row's width
        for r in rows:
            if r["wave_min_aa"] <= central_aa <= r["wave_max_aa"]:
                return fwhm_scale * r["fwhm_kms"]
        nearest = min(rows, key=lambda r: min(abs(central_aa - r["wave_min_aa"]),
                                              abs(central_aa - r["wave_max_aa"])))
        return fwhm_scale * nearest["fwhm_kms"]

    return build_gaussian_lsf(
        spectrum_wave_aa,
        windows,
        fwhm_kms=fwhm_fn,
        grouping_delta_aa=grouping_delta_aa,
        catalog=catalog,
        pad_mode=pad_mode,
    )


def build_hires_lsf(
    spectrum_wave_aa: np.ndarray,
    windows: LineWindowSet,
    *,
    setup: str,
    table: "str | Path | None" = None,
    fwhm_scale: float = 1.0,
    grouping_delta_aa: float = 10.0,
    catalog=None,
    pad_mode: str = "constant",
) -> "InstrumentLSF | IdentityLSF":
    """Keck/HIRES Gaussian LSF for one observing ``setup``, read from a per-setup table.

    The width of an echelle LSF depends on the decker, binning and night, so it is looked
    up by a ``setup`` label that you define, typically one per observing run.

    Parameters
    ----------
    setup : str
        Label of the rows to use.
    table : path, optional
        CSV whose header has at least the columns ``setup,wave_min_aa,wave_max_aa,fwhm_kms``,
        one row per setup and detector (``#`` comment lines are skipped; extra columns such
        as notes are ignored). A good source for ``fwhm_kms`` is the width of arc lines
        from the same night. Without ``table``, a file placed at
        ``tahr/data/lsf/hires/hires_lsf.csv`` is used.
    fwhm_scale : float
        Multiplies the tabulated width, for LSF-systematics variants.

    A line that falls between detectors takes the nearest row's width.
    See :func:`build_gaussian_lsf` for the kernel construction and the other parameters.
    """
    return _build_setup_lsf("hires", spectrum_wave_aa, windows, setup=setup, fwhm_scale=fwhm_scale,
                            grouping_delta_aa=grouping_delta_aa, catalog=catalog, pad_mode=pad_mode, table=table)


def build_xshooter_lsf(
    spectrum_wave_aa: np.ndarray,
    windows: LineWindowSet,
    *,
    setup: str,
    table: "str | Path | None" = None,
    fwhm_scale: float = 1.0,
    grouping_delta_aa: float = 10.0,
    catalog=None,
    pad_mode: str = "constant",
) -> "InstrumentLSF | IdentityLSF":
    """VLT/X-shooter Gaussian LSF for one arm/slit ``setup``, read from a per-setup table.

    Same table format and parameters as :func:`build_hires_lsf` (default file
    ``tahr/data/lsf/xshooter/xshooter_lsf.csv``). The nominal resolution in the ESO
    Phase 3 headers assumes a filled slit and is an upper bound on the width in good
    seeing; a width measured on telluric lines of the same exposure is preferable, and
    ``fwhm_scale`` lets you fit with both.
    """
    return _build_setup_lsf("xshooter", spectrum_wave_aa, windows, setup=setup, fwhm_scale=fwhm_scale,
                            grouping_delta_aa=grouping_delta_aa, catalog=catalog, pad_mode=pad_mode, table=table)


COS_G230L_DISP_AA = 0.39     # native G230L dispersion (A per detector pixel), COS IHB


def _load_cos_nuv_table(path: str) -> tuple[np.ndarray, np.ndarray]:
    """STScI COS NUV model LSF: header row of wavelengths (A), then one row per native pixel offset."""
    with open(path) as fh:
        lam = np.array([float(x) for x in fh.readline().split()])
        prof = np.loadtxt(fh)
    if prof.shape[1] != lam.size or prof.shape[0] % 2 != 1:
        raise ValueError(f"{path}: expected an odd number of rows x {lam.size} wavelength columns, got {prof.shape}")
    return lam, prof


def _cos_nuv_kernel(central_aa: float, dpix_aa: float, lam: np.ndarray, prof: np.ndarray,
                    native_disp_aa: float) -> np.ndarray:
    """The tabulated NUV profile at ``central_aa`` (linear in wavelength between columns), resampled from native
    detector pixels onto data pixels of width ``dpix_aa``; odd length, sum-normalized."""
    j = int(np.clip(np.searchsorted(lam, central_aa) - 1, 0, lam.size - 2))
    t = float(np.clip((central_aa - lam[j]) / (lam[j + 1] - lam[j]), 0.0, 1.0))
    col = (1.0 - t) * prof[:, j] + t * prof[:, j + 1]
    half_native = (col.size - 1) // 2
    x_native = np.arange(-half_native, half_native + 1) * native_disp_aa
    half = max(1, int(np.floor(half_native * native_disp_aa / dpix_aa)))
    x = np.arange(-half, half + 1) * dpix_aa
    k = np.interp(x, x_native, col, left=0.0, right=0.0)
    k = np.clip(k, 0.0, None)
    return k / k.sum()


def build_cos_nuv_lsf(
    spectrum_wave_aa: np.ndarray,
    windows: LineWindowSet,
    *,
    table: "str | Path | None" = None,
    native_disp_aa: float = COS_G230L_DISP_AA,
    grouping_delta_aa: float = 10.0,
    catalog=None,
    pad_mode: str = "constant",
) -> "InstrumentLSF | IdentityLSF":
    """COS NUV (G230L) LSF from the STScI tabulated model profile, one kernel per line group.

    Lets low-resolution G230L data, for example a non-detection, enter a Voigt fit so that
    the limit comes out of the fit itself. The table's rows are native detector pixels
    (``native_disp_aa`` per pixel, 0.39 A for G230L); each chunk's kernel is the column
    interpolated to the chunk's central wavelength and resampled onto the data's local pixel
    width. Combine with the FUV LSF on the same grid via :func:`combine_instrument_lsfs` (or as
    the ``"cosnuv"`` group of :func:`build_optical_lsf`).

    Parameters
    ----------
    table : path, optional
        The STScI COS NUV model LSF table: a header row of wavelengths (A), then one row per
        native pixel offset. tahr does not bundle it. When omitted, the path comes from
        ``$TAHR_COS_NUV_LSF`` or ``[lsf] cos_nuv_table`` in the config file (:mod:`tahr.config`).
    """
    if catalog is None:
        from .atomic import CATALOG as _C

        catalog = _C
    wave = np.asarray(spectrum_wave_aa, dtype=np.float64)
    if len(windows) == 0:
        return IdentityLSF()
    from .config import require_setting

    table = require_setting("lsf", "cos_nuv_table", table, what="The COS NUV LSF table", argument="table")
    lam, prof = _load_cos_nuv_table(str(Path(table).expanduser()))
    line_obs_aa = sorted({catalog.lookup(w.tempname).lam0_aa * (1.0 + w.z) for w in windows.windows})
    chunks: list[_ChunkSpec] = []
    for group in _group_line_wavelengths(line_obs_aa, grouping_delta_aa):
        start, stop = _wave_to_pixel_indices(wave, group[0] - 2.0 * grouping_delta_aa,
                                             group[-1] + 2.0 * grouping_delta_aa)
        start, stop = max(0, start), min(len(wave), stop)
        if stop - start < 2:
            continue
        central = 0.5 * (group[0] + group[-1])
        dpix = float(np.median(np.diff(wave[start:stop])))
        if dpix <= 0:
            continue
        chunks.append(_ChunkSpec(start, stop, _cos_nuv_kernel(central, dpix, lam, prof, native_disp_aa)))
    return _assemble_instrument_lsf(chunks, len(wave), pad_mode=pad_mode)


def build_optical_lsf(
    instrument: str,
    spectrum_wave_aa: np.ndarray,
    windows: LineWindowSet,
    **kwargs,
) -> "InstrumentLSF | IdentityLSF":
    """Dispatch to a table-driven LSF builder: ``"mike"``, ``"hires"``, ``"xshooter"`` or ``"cosnuv"``.

    ``kwargs`` go to :func:`build_mike_lsf` / :func:`build_hires_lsf` / :func:`build_xshooter_lsf` /
    :func:`build_cos_nuv_lsf` (HIRES and X-shooter need ``setup=``). Combine with a UV LSF built
    on the same grid via :func:`combine_instrument_lsfs`.
    """
    builders = {"mike": build_mike_lsf, "hires": build_hires_lsf, "xshooter": build_xshooter_lsf,
                "cosnuv": build_cos_nuv_lsf}
    if instrument not in builders:
        raise ValueError(f"build_optical_lsf: unknown instrument {instrument!r}; use one of {sorted(builders)}")
    return builders[instrument](spectrum_wave_aa, windows, **kwargs)


def _chunkspecs_from_lsf(lsf: "InstrumentLSF") -> list[_ChunkSpec]:
    """Recover the un-padded :class:`_ChunkSpec` list from an :class:`InstrumentLSF`.

    Inverts the symmetric padding applied by :func:`_assemble_instrument_lsf`:
    each kernel of true length ``L`` sits at ``[pad_left, pad_left + L)``.
    """
    kernels = np.asarray(lsf.kernels, dtype=np.float64)  # (n_chunks, max_klen)
    max_klen = kernels.shape[1]
    out: list[_ChunkSpec] = []
    for i, L in enumerate(lsf.kernel_lengths):
        pad_left = (max_klen - L) // 2
        kernel = kernels[i, pad_left : pad_left + L].copy()
        out.append(
            _ChunkSpec(int(lsf.chunk_starts[i]), int(lsf.chunk_stops[i]), kernel)
        )
    return out


def combine_instrument_lsfs(
    *lsfs: "InstrumentLSF | IdentityLSF",
    pad_mode: str | None = None,
) -> "InstrumentLSF | IdentityLSF":
    """Merge several LSFs built on the *same* spectrum grid into one.

    A joint UV+optical fit builds its LSF in parts — e.g. COS kernels for the
    UV lines via :func:`build_instrument_lsf` and a Gaussian via
    :func:`build_gaussian_lsf` for the MIKE lines — each covering a disjoint
    set of pixels of the same merged spectrum. This concatenates their chunks
    into one :class:`InstrumentLSF` that applies all of them.

    All :class:`InstrumentLSF` inputs must share the same ``n_wave``;
    :class:`IdentityLSF` inputs are ignored (they convolve nothing).
    """
    real = [l for l in lsfs if isinstance(l, InstrumentLSF)]
    if not real:
        return IdentityLSF()
    n_wave = real[0].n_wave
    for l in real:
        if l.n_wave != n_wave:
            raise ValueError(
                f"combine_instrument_lsfs: all LSFs must share n_wave; "
                f"got {l.n_wave} and {n_wave}"
            )
    chunks: list[_ChunkSpec] = []
    for l in real:
        chunks.extend(_chunkspecs_from_lsf(l))
    if pad_mode is None:
        pad_mode = getattr(real[0], "pad_mode", "constant")
    return _assemble_instrument_lsf(chunks, n_wave, pad_mode=pad_mode)


def build_joint_lsf(
    spectrum_wave_aa: np.ndarray,
    *,
    cos_windows: "LineWindowSet | None" = None,
    mike_windows: "LineWindowSet | None" = None,
    cos_kwargs: dict | None = None,
    mike_kwargs: dict | None = None,
    pad_mode: str = "constant",
) -> "InstrumentLSF | IdentityLSF":
    """Build a joint UV(COS)+optical(MIKE) LSF in one call.

    Wraps :func:`build_instrument_lsf` (for ``cos_windows``) and :func:`build_mike_lsf`
    (for ``mike_windows``) on the same spectrum grid and merges them with
    :func:`combine_instrument_lsfs` — the boilerplate every joint COS+MIKE fit repeats.
    Pass either group alone to get just that LSF.

    Parameters
    ----------
    spectrum_wave_aa : ndarray (n_wave,)
        Observed wavelengths of the (merged) spectrum to be fit.
    cos_windows, mike_windows : LineWindowSet, optional
        The UV and optical windows; each may be omitted.
    cos_kwargs, mike_kwargs : dict, optional
        Extra keyword args forwarded to :func:`build_instrument_lsf` and
        :func:`build_mike_lsf` respectively (e.g. ``{"cos_lifetime_position": 1}``).
    pad_mode : {"constant", "edge"}, default "constant"
        Over-read tail fill (see :class:`InstrumentLSF`); use ``"edge"`` for raw,
        un-normalized flux.
    """
    parts: list = []
    if cos_windows is not None and len(cos_windows) > 0:
        parts.append(
            build_instrument_lsf(
                spectrum_wave_aa, cos_windows, pad_mode=pad_mode, **(cos_kwargs or {})
            )
        )
    if mike_windows is not None and len(mike_windows) > 0:
        parts.append(
            build_mike_lsf(
                spectrum_wave_aa, mike_windows, pad_mode=pad_mode, **(mike_kwargs or {})
            )
        )
    parts = [p for p in parts if isinstance(p, InstrumentLSF)]
    if not parts:
        return IdentityLSF()
    if len(parts) == 1:
        return parts[0]
    return combine_instrument_lsfs(*parts, pad_mode=pad_mode)
