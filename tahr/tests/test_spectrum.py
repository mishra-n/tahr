"""Tests for tahr.spectrum.Spectrum."""

import numpy as np
import pytest
from astropy import units as u
from astropy.io import fits
from astropy.nddata import StdDevUncertainty

from tahr._constants import C_KMS
from tahr.atomic import CATALOG
from tahr.spectrum import (
    Spectrum,
    air_to_vacuum,
    fit_polynomial_continuum,
    vacuum_to_air,
)


def _make_arrays(n=20):
    wave = np.linspace(1100.0, 1200.0, n, dtype=np.float64)
    flux = np.ones(n, dtype=np.float64)
    sigma = 0.02 * np.ones(n, dtype=np.float64)
    return wave, flux, sigma


def test_from_arrays_basic():
    wave, flux, sigma = _make_arrays()
    s = Spectrum.from_arrays(wave, flux, sigma)
    assert len(s) == 20
    assert s.wave_aa.dtype == np.float64
    assert s.flux.dtype == np.float64
    assert s.sigma.dtype == np.float64
    assert s.mask is None


def test_from_arrays_with_mask():
    wave, flux, sigma = _make_arrays()
    mask = np.ones_like(wave, dtype=bool)
    mask[0] = False
    s = Spectrum.from_arrays(wave, flux, sigma, mask=mask)
    assert s.mask is not None
    assert s.mask[0] == False  # noqa: E712


def test_rejects_mismatched_lengths():
    wave = np.linspace(1100, 1200, 20)
    flux = np.ones(19)
    sigma = np.ones(20) * 0.02
    with pytest.raises(ValueError, match="length mismatch"):
        Spectrum.from_arrays(wave, flux, sigma)


def test_rejects_non_monotonic_wavelengths():
    wave = np.array([1.0, 3.0, 2.0, 4.0])
    flux = np.ones(4)
    sigma = np.ones(4)
    with pytest.raises(ValueError, match="strictly increasing"):
        Spectrum.from_arrays(wave, flux, sigma)


def test_from_specutils_converts_nm_to_aa():
    Spectrum1D = pytest.importorskip("specutils").Spectrum1D
    wave_nm = np.linspace(110.0, 120.0, 20)
    flux = np.ones(20)
    sigma = np.ones(20) * 0.02
    s1d = Spectrum1D(
        flux=u.Quantity(flux),
        spectral_axis=u.Quantity(wave_nm, unit=u.nm),
        uncertainty=StdDevUncertainty(sigma),
    )
    s = Spectrum.from_specutils(s1d)
    # nm → Å: ×10
    np.testing.assert_allclose(s.wave_aa, wave_nm * 10.0)


def test_from_specutils_strips_astropy():
    Spectrum1D = pytest.importorskip("specutils").Spectrum1D
    wave_aa = np.linspace(1100.0, 1200.0, 20)
    flux = np.ones(20)
    sigma = np.ones(20) * 0.02
    s1d = Spectrum1D(
        flux=u.Quantity(flux),
        spectral_axis=u.Quantity(wave_aa, unit=u.AA),
        uncertainty=StdDevUncertainty(sigma),
    )
    s = Spectrum.from_specutils(s1d)
    assert type(s.wave_aa) is np.ndarray
    assert type(s.flux) is np.ndarray
    assert type(s.sigma) is np.ndarray


def test_from_specutils_no_uncertainty_emits_warning_and_nan():
    Spectrum1D = pytest.importorskip("specutils").Spectrum1D
    wave_aa = np.linspace(1100.0, 1200.0, 20)
    flux = np.ones(20)
    s1d = Spectrum1D(
        flux=u.Quantity(flux),
        spectral_axis=u.Quantity(wave_aa, unit=u.AA),
    )
    with pytest.warns(UserWarning, match="no uncertainty"):
        s = Spectrum.from_specutils(s1d)
    assert np.all(np.isnan(s.sigma))


def test_promotes_to_float64():
    wave = np.linspace(1100, 1200, 20, dtype=np.float32)
    flux = np.ones(20, dtype=np.float32)
    sigma = np.ones(20, dtype=np.float32) * 0.02
    s = Spectrum.from_arrays(wave, flux, sigma)
    assert s.wave_aa.dtype == np.float64
    assert s.flux.dtype == np.float64
    assert s.sigma.dtype == np.float64


# --- air <-> vacuum conversion -------------------------------------------------


def test_air_vacuum_roundtrip():
    wave_air = np.array([3500.0, 5000.0, 5889.95, 8500.0])
    back = vacuum_to_air(air_to_vacuum(wave_air))
    np.testing.assert_allclose(back, wave_air, atol=1e-3)


def test_air_to_vacuum_shift_is_positive_and_correct():
    # Na I D2: air 5889.951 Å -> vacuum ≈ 5891.58 Å.
    wave_vac = air_to_vacuum(np.array([5889.951]))
    assert wave_vac[0] > 5889.951
    assert abs(wave_vac[0] - 5891.583) < 0.05


# --- MIKE FITS loader ----------------------------------------------------------


def _write_fake_mike(path, n=200, nan_index=None):
    """Write a minimal MIKE-format 1-D FITS (HDU0 header + HDU1 bintable)."""
    wave = np.linspace(5000.0, 5100.0, n)  # air Å
    flux = np.full(n, 1e-15)
    err = np.full(n, 1e-16)
    if nan_index is not None:
        flux[nan_index] = np.nan
    cols = fits.ColDefs([
        fits.Column(name="WAVELENGTH", format="D", array=wave, unit="Angstrom"),
        fits.Column(name="FLUX", format="D", array=flux),
        fits.Column(name="FLUX_FLATCORR", format="D", array=flux.copy()),
        fits.Column(name="ERROR", format="D", array=err),
    ])
    fits.HDUList(
        [fits.PrimaryHDU(), fits.BinTableHDU.from_columns(cols)]
    ).writeto(path, overwrite=True)


def test_from_mike_fits_drops_nan_and_converts(tmp_path):
    p = str(tmp_path / "fake_mike_1d.fits")
    _write_fake_mike(p, n=200, nan_index=100)
    s = Spectrum.from_mike_fits(p)
    assert len(s) == 199  # the NaN pixel is dropped
    assert np.all(np.isfinite(s.flux))
    assert np.all(np.diff(s.wave_aa) > 0)
    # air -> vacuum shifts wavelengths upward
    assert s.wave_aa.min() > 5000.0


def test_from_mike_fits_no_airvac(tmp_path):
    p = str(tmp_path / "fake_mike_1d.fits")
    _write_fake_mike(p, n=100)
    s = Spectrum.from_mike_fits(p, air_to_vac=False)
    assert abs(s.wave_aa.min() - 5000.0) < 1e-6


# --- Spectrum.concatenate ------------------------------------------------------


def test_concatenate_merges_and_sorts():
    a = Spectrum.from_arrays(np.array([1.0, 2.0, 3.0]), np.ones(3), np.ones(3))
    b = Spectrum.from_arrays(np.array([1.5, 2.5, 3.5]), 2 * np.ones(3), np.ones(3))
    m = Spectrum.concatenate(a, b)
    assert len(m) == 6
    np.testing.assert_array_equal(m.wave_aa, [1.0, 1.5, 2.0, 2.5, 3.0, 3.5])
    assert np.all(np.diff(m.wave_aa) > 0)


def test_concatenate_drops_duplicate_wavelengths():
    a = Spectrum.from_arrays(np.array([1.0, 2.0, 3.0]), np.ones(3), np.ones(3))
    b = Spectrum.from_arrays(np.array([2.0, 4.0]), np.ones(2), np.ones(2))
    m = Spectrum.concatenate(a, b)
    assert len(m) == 4  # the duplicate 2.0 is dropped
    assert np.all(np.diff(m.wave_aa) > 0)


def test_concatenate_requires_argument():
    with pytest.raises(ValueError, match="at least one"):
        Spectrum.concatenate()


# --- fit_polynomial_continuum -------------------------------------------------


def test_fit_polynomial_continuum_recovers_and_rejects_spike():
    wave = np.linspace(5970.0, 6025.0, 2000)
    true = 1000.0 + 2.0 * (wave - 6000.0)
    flux = true.copy()
    flux[500] += 5000.0  # cosmic-ray spike inside a continuum window
    cont = fit_polynomial_continuum(
        wave, flux, [(5970.0, 5990.0), (6010.0, 6025.0)], degree=2
    )
    np.testing.assert_allclose(cont, true, rtol=1e-3)


def test_fit_polynomial_continuum_too_few_points_raises():
    wave = np.linspace(5970.0, 6025.0, 2000)
    flux = np.ones_like(wave)
    with pytest.raises(ValueError, match="continuum windows"):
        fit_polynomial_continuum(wave, flux, [(5970.0, 5970.005)], degree=2)


# --- Spectrum.normalize_around_lines (line-driven, no wavelength ranges) -------


def test_normalize_around_lines_line_driven():
    z = 0.0
    c1 = CATALOG.lookup("NaI_5891").lam0_aa
    c2 = CATALOG.lookup("NaI_5897").lam0_aa
    wave = np.linspace(min(c1, c2) - 10.0, max(c1, c2) + 10.0, 4000)
    level = 1000.0 + 0.5 * (wave - wave.mean())

    def absorb(c):
        s = c * 15.0 / C_KMS
        return 1.0 - 0.6 * np.exp(-0.5 * ((wave - c) / s) ** 2)

    flux = level * absorb(c1) * absorb(c2)
    sp = Spectrum.from_arrays(wave, flux, np.full_like(wave, 10.0))
    norm = sp.normalize_around_lines(
        ["NaI_5891", "NaI_5897"], z=z, pad_kms=300.0, exclude_half_kms=120.0, degree=2
    )
    # continuum ≈ 1 away from the cores (+250 km/s off NaI_5891, outside ±120)
    tl = c1 * (1.0 + 250.0 / C_KMS)
    i = int(np.argmin(np.abs(norm.wave_aa - tl)))
    assert abs(norm.flux[i] - 1.0) < 0.02
    # line core still absorbed
    j = int(np.argmin(np.abs(norm.wave_aa - c1)))
    assert norm.flux[j] < 0.6


def test_normalize_around_lines_no_continuum_pixels_raises():
    z = 0.0
    c = CATALOG.lookup("NaI_5891").lam0_aa
    wave = np.linspace(c - 5.0, c + 5.0, 2000)
    sp = Spectrum.from_arrays(wave, np.full_like(wave, 1000.0), np.full_like(wave, 5.0))
    # exclude_half >= pad -> no line-free pixels left
    with pytest.raises(ValueError, match="continuum"):
        sp.normalize_around_lines(["NaI_5891"], z=z, pad_kms=100.0, exclude_half_kms=200.0)


# --- Spectrum.from_fits_table -------------------------------------------------


def _write_fits_table(path, *, with_continuum):
    wave = np.linspace(1200.0, 1210.0, 60)
    cont = np.full_like(wave, 5.0)
    flux = cont * 0.9
    err = cont * 0.05
    cols = [
        fits.Column(name="wave", format="D", array=wave),
        fits.Column(name="flux", format="D", array=flux),
        fits.Column(name="error", format="D", array=err),
    ]
    if with_continuum:
        cols.append(fits.Column(name="continuum", format="D", array=cont))
    fits.HDUList(
        [fits.PrimaryHDU(), fits.BinTableHDU.from_columns(fits.ColDefs(cols))]
    ).writeto(path, overwrite=True)


def test_from_fits_table_with_continuum_column_normalizes(tmp_path):
    p = str(tmp_path / "spec.fits")
    _write_fits_table(p, with_continuum=True)
    s = Spectrum.from_fits_table(p, continuum_column="continuum")
    np.testing.assert_allclose(s.flux, 0.9, atol=1e-9)
    np.testing.assert_allclose(s.sigma, 0.05, atol=1e-9)
    assert np.all(np.diff(s.wave_aa) > 0)


def test_from_fits_table_raw_when_no_continuum_column(tmp_path):
    p = str(tmp_path / "raw.fits")
    _write_fits_table(p, with_continuum=False)
    s = Spectrum.from_fits_table(p)
    np.testing.assert_allclose(s.flux, 4.5, atol=1e-9)  # raw, un-normalized (5.0 * 0.9)
    assert np.all(np.diff(s.wave_aa) > 0)
