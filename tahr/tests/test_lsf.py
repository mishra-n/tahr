"""Tests for tahr.lsf."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tahr.lsf import (
    IdentityLSF,
    InstrumentLSF,
    build_gaussian_lsf,
    build_instrument_lsf,
    build_joint_lsf,
    build_mike_lsf,
    combine_instrument_lsfs,
)
from tahr.atomic import CATALOG
from tahr.windows import LineWindowSet


def test_identity_lsf_returns_input():
    lsf = IdentityLSF()
    flux = jnp.array([1.0, 0.8, 0.5, 0.9, 1.0])
    out = lsf(flux)
    np.testing.assert_array_equal(np.asarray(out), np.asarray(flux))


def test_build_lsf_no_windows_returns_identity():
    wave = np.linspace(1200.0, 1300.0, 1000)
    lsf = build_instrument_lsf(wave, LineWindowSet())
    assert isinstance(lsf, IdentityLSF)


def test_build_cos_lsf_for_lya():
    wave = np.linspace(1200.0, 1300.0, 5000)
    windows = LineWindowSet.uniform(tempnames=["HI_1215"], z=0.0, vmin=-500.0, vmax=500.0)
    lsf = build_instrument_lsf(wave, windows, cos_lifetime_position=4)
    assert not isinstance(lsf, IdentityLSF)
    assert len(lsf.kernel_lengths) >= 1
    # All kernels normalize to ~1
    for ki, klen in enumerate(lsf.kernel_lengths):
        k = np.asarray(lsf.kernels[ki][:klen])
        assert abs(k.sum() - 1.0) < 1e-6


def test_lsf_widens_delta():
    wave = np.linspace(1200.0, 1300.0, 5000)
    windows = LineWindowSet.uniform(tempnames=["HI_1215"], z=0.0, vmin=-500.0, vmax=500.0)
    lsf = build_instrument_lsf(wave, windows, cos_lifetime_position=4)
    center_idx = int(np.argmin(np.abs(wave - 1215.67)))
    flux = np.ones_like(wave)
    flux[center_idx] = 100.0  # δ above unit continuum
    out = np.asarray(lsf(jnp.asarray(flux)))
    # Peak should be much lower (LSF spreads it out)
    assert out[center_idx] < 30.0
    # Adjacent pixels should be elevated
    assert out[center_idx - 1] > 1.5
    assert out[center_idx + 1] > 1.5


def test_lsf_preserves_continuum_interior():
    """Convolving a flat unit-flux spectrum gives unit flux at interior pixels (mode='same'
    boundary effects are expected at chunk edges, where the zero-padding shortens
    the effective kernel)."""
    wave = np.linspace(1200.0, 1300.0, 5000)
    windows = LineWindowSet.uniform(tempnames=["HI_1215"], z=0.0, vmin=-500.0, vmax=500.0)
    lsf = build_instrument_lsf(wave, windows, cos_lifetime_position=4)
    flux = jnp.ones_like(jnp.asarray(wave))
    out = np.asarray(lsf(flux))
    # Find chunk extent
    chunk_starts = lsf.chunk_starts
    chunk_stops = lsf.chunk_stops
    max_kernel_half = max(lsf.kernel_lengths) // 2
    # Interior pixels (well inside any chunk) must round-trip to 1
    interior = np.ones_like(out, dtype=bool)
    for s, e in zip(chunk_starts, chunk_stops):
        interior[s : s + max_kernel_half] = False
        interior[e - max_kernel_half : e] = False
    np.testing.assert_allclose(out[interior], 1.0, atol=1e-6)


def test_jit_matches_eager():
    wave = np.linspace(1200.0, 1300.0, 5000)
    windows = LineWindowSet.uniform(tempnames=["HI_1215"], z=0.0, vmin=-500.0, vmax=500.0)
    lsf = build_instrument_lsf(wave, windows, cos_lifetime_position=4)
    flux = jnp.linspace(0.5, 1.0, len(wave))
    out_eager = lsf(flux)
    out_jit = jax.jit(lambda f: lsf(f))(flux)
    np.testing.assert_allclose(np.asarray(out_eager), np.asarray(out_jit), rtol=1e-10, atol=1e-30)


def test_lsf_for_fuse_wavelengths():
    wave = np.linspace(950.0, 1050.0, 5000)
    windows = LineWindowSet.uniform(tempnames=["HI_1025"], z=0.0, vmin=-500.0, vmax=500.0)
    lsf = build_instrument_lsf(wave, windows)
    # HI_1025 is at 1025.7 Å — FUSE regime (below 1100)
    assert not isinstance(lsf, IdentityLSF)
    # Apply, verify interior pixels preserve continuum
    flux = jnp.ones_like(jnp.asarray(wave))
    out = np.asarray(lsf(flux))
    max_kernel_half = max(lsf.kernel_lengths) // 2
    interior = np.ones_like(out, dtype=bool)
    for s, e in zip(lsf.chunk_starts, lsf.chunk_stops):
        interior[s : s + max_kernel_half] = False
        interior[e - max_kernel_half : e] = False
    np.testing.assert_allclose(out[interior], 1.0, atol=1e-6)


def test_lsf_for_stis_wavelengths():
    wave = np.linspace(2200.0, 2700.0, 5000)
    z = 2500.0 / 1548.2049 - 1.0
    windows = LineWindowSet.uniform(tempnames=["CIV_1548"], z=z, vmin=-500.0, vmax=500.0)
    lsf = build_instrument_lsf(wave, windows)
    assert not isinstance(lsf, IdentityLSF)
    flux = jnp.ones_like(jnp.asarray(wave))
    out = np.asarray(lsf(flux))
    max_kernel_half = max(lsf.kernel_lengths) // 2
    interior = np.ones_like(out, dtype=bool)
    for s, e in zip(lsf.chunk_starts, lsf.chunk_stops):
        interior[s : s + max_kernel_half] = False
        interior[e - max_kernel_half : e] = False
    np.testing.assert_allclose(out[interior], 1.0, atol=1e-6)


def test_lsf_is_pure_static_no_grads_through_it():
    """LSF has no trainable parameters; grad through it should be a no-op for the LSF."""
    import equinox as eqx

    wave = np.linspace(1200.0, 1300.0, 5000)
    windows = LineWindowSet.uniform(tempnames=["HI_1215"], z=0.0, vmin=-500.0, vmax=500.0)
    lsf = build_instrument_lsf(wave, windows)
    trainable, _ = eqx.partition(lsf, eqx.is_inexact_array)
    leaves = jax.tree_util.tree_leaves(trainable)
    # No trainable leaves
    for leaf in leaves:
        assert leaf is None or not hasattr(leaf, "shape")


def test_lp1_loading():
    wave = np.linspace(1200.0, 1300.0, 5000)
    windows = LineWindowSet.uniform(tempnames=["HI_1215"], z=0.0, vmin=-500.0, vmax=500.0)
    # LP1 has different file structure; ensure it works
    lsf = build_instrument_lsf(wave, windows, cos_lifetime_position=1)
    assert not isinstance(lsf, IdentityLSF)


def test_lp2_loading():
    wave = np.linspace(1200.0, 1300.0, 5000)
    windows = LineWindowSet.uniform(tempnames=["HI_1215"], z=0.0, vmin=-500.0, vmax=500.0)
    lsf = build_instrument_lsf(wave, windows, cos_lifetime_position=2)
    assert not isinstance(lsf, IdentityLSF)


def test_stis_pixel_scale_ratio_clean_with_explicit_stis_wave():
    """The pixel-scale ratio at a STIS-regime wavelength must not be corrupted by
    the COS-STIS wavelength gap in a merged grid. Passing the STIS-only array
    via `stis_observed_wave_aa` should give the same ratio as the fallback that
    subsets the merged grid above the STIS breakpoint; what matters is that
    NEITHER picks up the huge inter-instrument gap diff."""
    from tahr.lsf import _stis_pixel_scale_ratio_fn

    wave_cos = np.linspace(1100.0, 1800.0, 5000)
    wave_stis = np.linspace(1990.0, 2780.0, 4000)  # ~190 Å gap from COS
    wave_merged = np.concatenate([wave_cos, wave_stis])

    # 1) Direct ratio from pure STIS array
    ratio_stis = _stis_pixel_scale_ratio_fn(wave_stis)
    # 2) Direct ratio from merged array (the BAD way — corrupted by gap)
    ratio_merged_bad = _stis_pixel_scale_ratio_fn(wave_merged)

    # Both at λ=2200 Å (well inside STIS, far from the COS-STIS gap)
    val_clean = float(ratio_stis(2200.0))
    val_bad = float(ratio_merged_bad(2200.0))
    # Clean should be close to 1.0 (STIS pixel scale ≈ LSF pixel scale)
    assert 0.1 < val_clean < 10.0
    # The bad ratio at 2200 might be similar (because interp finds STIS neighbors),
    # but check that the corrupted ratio at the GAP wavelength is huge
    val_bad_gap = float(ratio_merged_bad(1894.0))  # midway through the COS-STIS gap
    # Clean ratio shouldn't even cover this wavelength (no STIS pixels there);
    # extrapolates to the boundary value, which is sane
    val_clean_gap_extrap = float(ratio_stis(1894.0))
    # The bad merged ratio at 1894 is contaminated by the giant diff (~190 Å)
    assert val_bad_gap > 100.0, f"merged-grid ratio at gap should be huge, got {val_bad_gap}"
    # The pure-STIS extrapolation should still be a sane number
    assert 0.1 < val_clean_gap_extrap < 10.0


def test_build_instrument_lsf_with_stis_observed_wave():
    """Smoke test: build_instrument_lsf accepts stis_observed_wave_aa and runs end-to-end."""
    wave_cos = np.linspace(1100.0, 1800.0, 5000)
    wave_stis = np.linspace(1990.0, 2780.0, 4000)
    wave_merged = np.concatenate([wave_cos, wave_stis])
    z = 2200.0 / 1548.2049 - 1.0
    windows = LineWindowSet.uniform(tempnames=["CIV_1548"], z=z, vmin=-300.0, vmax=300.0)

    lsf = build_instrument_lsf(wave_merged, windows, stis_observed_wave_aa=wave_stis)
    assert not isinstance(lsf, IdentityLSF)
    assert len(lsf.kernel_lengths) >= 1


def test_stis_ratio_fn_rejects_too_short_wave():
    """The ratio fn needs at least 2 pixels to compute diffs."""
    from tahr.lsf import _stis_pixel_scale_ratio_fn

    with pytest.raises(ValueError, match="at least 2 pixels"):
        _stis_pixel_scale_ratio_fn(np.array([2000.0]))


def test_multiple_lines_one_chunk():
    """Two lines close in wavelength should merge into a single chunk."""
    wave = np.linspace(1200.0, 1300.0, 5000)
    # CIV_1548 at 1548.2 - HI_1215 at 1215.67 — but to test merging, use lines very close
    # Use HI_1215 + a hypothetical line nearby
    windows = LineWindowSet.uniform(tempnames=["HI_1215"], z=0.0, vmin=-300.0, vmax=300.0)
    windows = windows.add_window("HI_1215", 0.001, [(-300.0, 300.0)])  # at z=0.001, λ≈1216.9
    lsf = build_instrument_lsf(wave, windows, grouping_delta_aa=10.0)
    # Both HI_1215 observations within 1.2 Å of each other → one chunk
    assert len(lsf.kernel_lengths) == 1


# --- Gaussian (MIKE / optical) LSF --------------------------------------------


def _optical_grid():
    """A wavelength grid covering the Na I D doublet at z = 0."""
    return np.linspace(5850.0, 5950.0, 4000)


def test_build_gaussian_lsf_basic():
    wave = _optical_grid()
    windows = LineWindowSet.uniform(tempnames=["NaI_5891"], z=0.0, vmin=-300.0, vmax=300.0)
    lsf = build_gaussian_lsf(wave, windows, fwhm_kms=12.0)
    assert not isinstance(lsf, IdentityLSF)
    assert len(lsf.kernel_lengths) >= 1
    # Every kernel sum-normalizes to ~1.
    for ki, klen in enumerate(lsf.kernel_lengths):
        k = np.asarray(lsf.kernels[ki])
        assert abs(k.sum() - 1.0) < 1e-6


def test_build_gaussian_lsf_no_windows_returns_identity():
    lsf = build_gaussian_lsf(_optical_grid(), LineWindowSet(), fwhm_kms=12.0)
    assert isinstance(lsf, IdentityLSF)


def test_gaussian_lsf_widens_delta():
    wave = _optical_grid()
    windows = LineWindowSet.uniform(tempnames=["NaI_5891"], z=0.0, vmin=-300.0, vmax=300.0)
    lsf = build_gaussian_lsf(wave, windows, fwhm_kms=12.0)
    center = int(np.argmin(np.abs(wave - 5891.5833)))
    flux = np.ones_like(wave)
    flux[center] = 100.0
    out = np.asarray(lsf(jnp.asarray(flux)))
    assert out[center] < 60.0          # the δ is spread out
    assert out[center - 1] > 1.5       # adjacent pixels elevated
    assert out[center + 1] > 1.5


def test_gaussian_lsf_preserves_continuum_interior():
    wave = _optical_grid()
    windows = LineWindowSet.uniform(tempnames=["NaI_5891"], z=0.0, vmin=-300.0, vmax=300.0)
    lsf = build_gaussian_lsf(wave, windows, fwhm_kms=12.0)
    out = np.asarray(lsf(jnp.ones_like(jnp.asarray(wave))))
    half = max(lsf.kernel_lengths) // 2
    interior = np.ones_like(out, dtype=bool)
    for s, e in zip(lsf.chunk_starts, lsf.chunk_stops):
        interior[s : s + half] = False
        interior[e - half : e] = False
    np.testing.assert_allclose(out[interior], 1.0, atol=1e-6)


def test_gaussian_lsf_fwhm_scaling():
    """A larger FWHM produces a wider kernel."""
    wave = _optical_grid()
    windows = LineWindowSet.uniform(tempnames=["NaI_5891"], z=0.0, vmin=-300.0, vmax=300.0)
    narrow = build_gaussian_lsf(wave, windows, fwhm_kms=6.0)
    wide = build_gaussian_lsf(wave, windows, fwhm_kms=24.0)
    assert max(wide.kernel_lengths) > max(narrow.kernel_lengths)


# --- combine_instrument_lsfs --------------------------------------------------


def _merged_uv_optical_grid():
    """A merged grid with a UV segment and a disjoint optical segment."""
    return np.concatenate(
        [np.linspace(1200.0, 1300.0, 5000), np.linspace(5850.0, 5950.0, 5000)]
    )


def test_combine_instrument_lsfs_chunk_count():
    wave = _merged_uv_optical_grid()
    uv_win = LineWindowSet.uniform(tempnames=["HI_1215"], z=0.0, vmin=-300.0, vmax=300.0)
    opt_win = LineWindowSet.uniform(tempnames=["NaI_5891"], z=0.0, vmin=-300.0, vmax=300.0)
    lsf_uv = build_instrument_lsf(wave, uv_win, cos_lifetime_position=4)
    lsf_opt = build_gaussian_lsf(wave, opt_win, fwhm_kms=12.0)
    combined = combine_instrument_lsfs(lsf_uv, lsf_opt)
    assert combined.n_wave == len(wave)
    assert len(combined.kernel_lengths) == len(lsf_uv.kernel_lengths) + len(
        lsf_opt.kernel_lengths
    )


def test_combine_instrument_lsfs_applies_both_regions():
    wave = _merged_uv_optical_grid()
    uv_win = LineWindowSet.uniform(tempnames=["HI_1215"], z=0.0, vmin=-300.0, vmax=300.0)
    opt_win = LineWindowSet.uniform(tempnames=["NaI_5891"], z=0.0, vmin=-300.0, vmax=300.0)
    lsf_uv = build_instrument_lsf(wave, uv_win, cos_lifetime_position=4)
    lsf_opt = build_gaussian_lsf(wave, opt_win, fwhm_kms=12.0)
    combined = combine_instrument_lsfs(lsf_uv, lsf_opt)
    flux = np.ones(len(wave))
    uv_c = int(np.argmin(np.abs(wave - 1215.6701)))
    opt_c = int(np.argmin(np.abs(wave - 5891.5833)))
    flux[uv_c] = 50.0
    flux[opt_c] = 50.0
    out = np.asarray(combined(jnp.asarray(flux)))
    # both deltas are spread by their respective kernels
    assert out[uv_c] < 50.0 and out[opt_c] < 50.0
    assert out[uv_c - 1] > 1.5 and out[opt_c - 1] > 1.5


def test_combine_instrument_lsfs_nwave_mismatch_raises():
    win = LineWindowSet.uniform(tempnames=["NaI_5891"], z=0.0, vmin=-300.0, vmax=300.0)
    l1 = build_gaussian_lsf(np.linspace(5850.0, 5950.0, 4000), win, fwhm_kms=12.0)
    l2 = build_gaussian_lsf(np.linspace(5850.0, 5950.0, 3000), win, fwhm_kms=12.0)
    with pytest.raises(ValueError, match="n_wave"):
        combine_instrument_lsfs(l1, l2)


def test_combine_instrument_lsfs_all_identity():
    assert isinstance(
        combine_instrument_lsfs(IdentityLSF(), IdentityLSF()), IdentityLSF
    )


# --- MIKE LSF (data-file driven) ----------------------------------------------

# A per-arm table in the format build_mike_lsf reads (the bundled MIKE table is site data).
_MIKE_TABLE = """# test table
arm,wave_min_aa,wave_max_aa,fwhm_kms,resolution
blue,3313.0,5065.0,9.8,30500
red,4811.0,9416.0,12.0,25100
"""


@pytest.fixture
def mike_table(tmp_path):
    path = tmp_path / "mike_lsf.csv"
    path.write_text(_MIKE_TABLE)
    return path


def test_load_mike_lsf_table(mike_table):
    from tahr.lsf import _load_mike_lsf_table

    table = _load_mike_lsf_table(mike_table)
    arms = {row[0] for row in table}
    assert {"blue", "red"} <= arms
    for arm, wlo, whi, fwhm, res in table:
        assert wlo < whi
        assert 5.0 < fwhm < 20.0   # MIKE arms: 9.8 / 12.0 km/s
        assert res > 1000


def test_build_gaussian_lsf_accepts_callable_fwhm():
    """fwhm_kms may be a callable; a constant callable matches the float form."""
    wave = _optical_grid()
    win = LineWindowSet.uniform(tempnames=["NaI_5891"], z=0.0, vmin=-300.0, vmax=300.0)
    const = build_gaussian_lsf(wave, win, fwhm_kms=12.0)
    callable_form = build_gaussian_lsf(wave, win, fwhm_kms=lambda _c: 12.0)
    flux = jnp.asarray(np.linspace(0.5, 1.0, len(wave)))
    np.testing.assert_allclose(
        np.asarray(const(flux)), np.asarray(callable_form(flux)), atol=1e-12
    )


def test_build_mike_lsf_routes_by_arm(mike_table):
    """build_mike_lsf looks the FWHM up by observed wavelength: a Na I (red-arm)
    line gets the 12.0 km/s kernel, a Ca II (blue-arm) line the 9.8 km/s one —
    matching build_gaussian_lsf called with those explicit FWHMs."""
    red_grid = np.linspace(5860.0, 5930.0, 4000)
    blue_grid = np.linspace(3905.0, 3965.0, 4000)
    red_win = LineWindowSet.uniform(tempnames=["NaI_5891"], z=0.0, vmin=-300.0, vmax=300.0)
    blue_win = LineWindowSet.uniform(tempnames=["CaII_3934"], z=0.0, vmin=-300.0, vmax=300.0)

    rng = np.random.default_rng(3)
    red_flux = jnp.asarray(rng.uniform(0.5, 1.0, len(red_grid)))
    blue_flux = jnp.asarray(rng.uniform(0.5, 1.0, len(blue_grid)))

    np.testing.assert_allclose(
        np.asarray(build_mike_lsf(red_grid, red_win, table=mike_table)(red_flux)),
        np.asarray(build_gaussian_lsf(red_grid, red_win, fwhm_kms=12.0)(red_flux)),
        atol=1e-12,
    )
    np.testing.assert_allclose(
        np.asarray(build_mike_lsf(blue_grid, blue_win, table=mike_table)(blue_flux)),
        np.asarray(build_gaussian_lsf(blue_grid, blue_win, fwhm_kms=9.8)(blue_flux)),
        atol=1e-12,
    )


# --- build_joint_lsf + pad_mode -----------------------------------------------


def test_build_joint_lsf_mike_only_is_instrument_lsf(mike_table):
    wave = np.linspace(5880.0, 6090.0, 40000)
    mike = LineWindowSet.per_line(
        tempnames=["NaI_5891", "NaI_5897"], z=0.0173, default_half_kms=300.0
    )
    lsf = build_joint_lsf(wave, mike_windows=mike, mike_kwargs={"table": mike_table})
    assert isinstance(lsf, InstrumentLSF)


def test_build_joint_lsf_empty_returns_identity():
    wave = np.linspace(1200.0, 1300.0, 1000)
    assert isinstance(build_joint_lsf(wave), IdentityLSF)


def test_build_joint_lsf_combines_cos_and_mike(mike_table):
    # UV grid for COS lines + optical grid for MIKE lines on one merged array, with a
    # realistic wavelength gap between them (as in a real COS+MIKE merge) so the two
    # instrument chunks stay distinct.
    uv_grid = np.linspace(1520.0, 1540.0, 8000)
    mid_grid = np.linspace(2500.0, 3500.0, 2000)  # filler gap
    opt_grid = np.linspace(5880.0, 5980.0, 40000)
    wave = np.concatenate([uv_grid, mid_grid, opt_grid])
    cos_win = LineWindowSet.per_line(tempnames=["SiII_1526"], z=0.0, default_half_kms=200.0)
    mike_win = LineWindowSet.per_line(tempnames=["NaI_5891"], z=0.0, default_half_kms=200.0)
    lsf = build_joint_lsf(wave, cos_windows=cos_win, mike_windows=mike_win,
                          cos_kwargs={"cos_lifetime_position": 1}, mike_kwargs={"table": mike_table})
    assert isinstance(lsf, InstrumentLSF)
    # one chunk per instrument region (COS + MIKE)
    assert len(lsf.kernel_lengths) == 2


def test_pad_mode_edge_matches_constant_on_normalized_data():
    wave = np.linspace(5880.0, 5980.0, 40000)
    win = LineWindowSet.per_line(tempnames=["NaI_5891"], z=0.0, default_half_kms=200.0)
    g_const = build_gaussian_lsf(wave, win, fwhm_kms=12.0, pad_mode="constant")
    g_edge = build_gaussian_lsf(wave, win, fwhm_kms=12.0, pad_mode="edge")
    assert g_const.pad_mode == "constant"
    assert g_edge.pad_mode == "edge"
    c = CATALOG.lookup("NaI_5891").lam0_aa
    flux = 1.0 - 0.5 * np.exp(-0.5 * ((wave - c) / 0.2) ** 2)
    fc = np.asarray(g_const(jnp.asarray(flux)))
    fe = np.asarray(g_edge(jnp.asarray(flux)))
    np.testing.assert_allclose(fc, fe, atol=1e-9)


def _kernel_fwhm_px(kernel):
    """FWHM in pixels by linear interpolation on both flanks."""
    k = np.asarray(kernel, float)
    half = k.max() / 2.0
    above = np.where(k >= half)[0]
    left = np.interp(half, [k[above[0] - 1], k[above[0]]], [above[0] - 1, above[0]])
    right = np.interp(half, [k[above[-1] + 1], k[above[-1]]], [above[-1] + 1, above[-1]])
    return float(right - left)


def test_kernels_are_centred():
    """convolve(mode='same') puts the kernel centre at len//2.

    An off-centre kernel translates the whole model. The FUSE grid was previously
    np.arange(-39, 41) — 80 samples with the peak at index 39 — which blueshifted
    every FUSE line by one pixel (~3.8 km/s on a 0.013 A/px grid).
    """
    from tahr.lsf import _load_fuse_kernel

    k, _ = _load_fuse_kernel()
    assert len(k) % 2 == 1, "FUSE kernel must be odd-length to be centrable"
    assert int(np.argmax(k)) == len(k) // 2

    # and the kernels actually assembled into an InstrumentLSF, per regime
    for tempname, lo, hi, step in (("HI_1025", 1000.0, 1060.0, 0.013),     # FUSE
                                   ("HI_1215", 1195.0, 1240.0, 0.01),      # COS
                                   ("FeII_2600", 2580.0, 2620.0, 0.02)):  # STIS
        wave = np.arange(lo, hi, step)
        windows = LineWindowSet.uniform(tempnames=[tempname], z=0.0,
                                        vmin=-400.0, vmax=400.0)
        lsf = build_instrument_lsf(wave, windows)
        if isinstance(lsf, IdentityLSF):
            continue
        for i, klen in enumerate(lsf.kernel_lengths):
            kern = np.asarray(lsf.kernels[i])[:klen]
            assert int(np.argmax(kern)) == len(kern) // 2, f"{tempname} kernel off-centre"


def test_fuse_kernel_width_is_grid_independent():
    """The FUSE kernel is tabulated on NATIVE pixels, so it must be rescaled.

    Without the stretch, a CalFUSE product (0.013 A/px) gets a kernel ~2x too broad
    (R ~ 7100, below the handbook's 9000-23000). With it, every grid yields the same
    physical width: 11.15 px x 6.7 mA = 0.0747 A = 21.7 km/s at 1030 A, matching the
    standard 0.075 A FUSE LSF to 0.4%.
    """
    from tahr._constants import C_KMS

    widths = []
    for disp in (0.0065, 0.013, 0.02):
        wave = np.arange(1000.0, 1060.0, disp)
        windows = LineWindowSet.uniform(tempnames=["HI_1025"], z=0.0, vmin=-500.0, vmax=500.0)
        lsf = build_instrument_lsf(wave, windows)
        kern = np.asarray(lsf.kernels[0])[: lsf.kernel_lengths[0]]
        assert int(np.argmax(kern)) == len(kern) // 2, f"off-centre at {disp} A/px"
        widths.append(_kernel_fwhm_px(kern) * disp / 1025.7223 * C_KMS)

    for w in widths:
        assert 20.7 < w < 22.7, f"FUSE FWHM {w:.1f} km/s outside 21.7 +/- 1"
    assert max(widths) - min(widths) < 0.5      # grid-independent


def test_chunk_at_end_of_grid_is_convolved():
    """A chunk starting within max_chunk_len of the end of the grid must still convolve.

    ``lax.dynamic_slice`` CLAMPS an out-of-range start index and
    ``lax.dynamic_update_slice`` clamps it identically, so before the padding fix such a
    chunk read, convolved and wrote back a DIFFERENT pixel range and its own window came
    out at infinite resolution. Found on [private notes][system].py, whose
    Ly-alpha chunk starts 2037 px from the end of a 65626-px grid against
    max_chunk_len = 6614: a delta at 1792.268 A came back completely unbroadened while
    1697-1721 A was convolved instead.
    """
    wave = np.arange(1200.0, 1320.0, 0.01)
    z_wide = 1250.0 / 1215.6701 - 1.0     # a wide chunk, which sets max_chunk_len
    z_edge = 1319.0 / 1215.6701 - 1.0     # a narrow chunk hard against the red end
    windows = (LineWindowSet.uniform(tempnames=["HI_1215"], z=z_wide, vmin=-900.0, vmax=900.0)
               + LineWindowSet.uniform(tempnames=["HI_1215"], z=z_edge, vmin=-100.0, vmax=100.0))
    lsf = build_instrument_lsf(wave, windows)
    assert max(lsf.chunk_starts) + lsf.max_chunk_len > lsf.n_wave, "not the pathological case"

    i = int(np.argmin(np.abs(wave - 1319.0)))
    flux = np.ones_like(wave)
    flux[i] = 0.0
    out = np.asarray(lsf(jnp.asarray(flux)))
    assert out.shape == wave.shape
    assert out[i] > 0.2, "delta in the end-of-grid chunk came back unconvolved"
    assert int(np.sum(np.abs(out[i - 30:i + 30] - 1.0) > 1e-3)) > 5


def test_stis_grating_override_selects_e230m():
    """``stis_grating`` must override the legacy '< 2800 A -> G230M' rule.

    That rule can never select E230M below 2800 A, yet tahr's own pixel-scale reference
    (data/lsf/stis/of8g59020_x1d.fits) IS an E230M x1d spanning 1984.8-2820.3 A, and every
    CUBS STIS coadd is E230M. ``None`` must still reproduce the legacy rule bit-for-bit so
    configs written before this keyword stay on their validated path.
    """
    wave = np.arange(2000.0, 2300.0, 0.0326364)
    z = 2054.82 / CATALOG.lookup("SiIV_1393").lam0_aa - 1.0
    windows = LineWindowSet.uniform(tempnames=["SiIV_1393"], z=z, vmin=-300.0, vmax=300.0)
    kw = dict(instrument_breakpoints_aa=(1100.0, 1900.0))

    default = build_instrument_lsf(wave, windows, **kw)
    forced_g = build_instrument_lsf(wave, windows, stis_grating="G230M", **kw)
    forced_e = build_instrument_lsf(wave, windows, stis_grating="E230M", **kw)

    # None == the legacy rule, exactly.
    np.testing.assert_allclose(np.asarray(default.kernels), np.asarray(forced_g.kernels))
    # E230M is a genuinely different, narrower kernel (R ~ 30000 against ~ 27000 here).
    assert forced_e.kernel_lengths != forced_g.kernel_lengths
    fwhm_e = _kernel_fwhm_px(np.asarray(forced_e.kernels)[0])
    fwhm_g = _kernel_fwhm_px(np.asarray(forced_g.kernels)[0])
    assert fwhm_e < fwhm_g


def test_stis_grating_and_aperture_must_match():
    """The two STIS gratings have different aperture vocabularies; a mismatch must raise."""
    wave = np.arange(2000.0, 2300.0, 0.0326364)
    z = 2054.82 / CATALOG.lookup("SiIV_1393").lam0_aa - 1.0
    windows = LineWindowSet.uniform(tempnames=["SiIV_1393"], z=z, vmin=-300.0, vmax=300.0)
    with pytest.raises(ValueError, match="aperture"):
        build_instrument_lsf(wave, windows, stis_grating="E230M",
                             stis_aperture_e230m="0.5",   # a G230M slit name
                             instrument_breakpoints_aa=(1100.0, 1900.0))
