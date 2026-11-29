"""Per-setup optical Gaussian LSFs (Keck/HIRES, VLT/X-shooter) and the optical catalog rows."""
import jax.numpy as jnp
import numpy as np
import pytest

from tahr._constants import C_KMS
from tahr.atomic import CATALOG
from tahr.lsf import (
    _load_setup_lsf_table,
    build_gaussian_lsf,
    build_hires_lsf,
    build_optical_lsf,
    build_xshooter_lsf,
    combine_instrument_lsfs,
    build_instrument_lsf,
)
from tahr.windows import LineWindowSet

HIRES_J1553 = "KOA_2012-04-13_U059Hb_C1_UV"
HIRES_J0209 = "KOA_2008-08-22_CS280Hr_C1_RED"


def _measured_fwhm_kms(wave, out, centre, half=200):
    """FWHM of a convolved delta from its second moment, within +-half px of it (chunk edges excluded)."""
    sl = slice(centre - half, centre + half + 1)
    wave = wave[sl]
    p = 1.0 - np.asarray(out)[sl]
    p = np.clip(p, 0, None)
    mu = np.sum(wave * p) / np.sum(p)
    sig = np.sqrt(np.sum((wave - mu) ** 2 * p) / np.sum(p))
    return 2.3548 * sig / mu * C_KMS


@pytest.mark.parametrize("setup,ref", [(HIRES_J1553, 5.745), (HIRES_J0209, 5.548)])
def test_hires_lsf_recovers_tabulated_fwhm(setup, ref):
    """A 1-pixel absorption convolved with build_hires_lsf has the tabulated FWHM (to 1 %)."""
    z = 0.08292 if setup == HIRES_J1553 else 0.390472
    lam = CATALOG.df.loc["CaII_3969", "lam0_aa"] * (1 + z)
    wave = lam * np.exp(np.arange(-3000, 3001) * 0.25 / C_KMS)      # 0.25 km/s pixels
    win = LineWindowSet.uniform(tempnames=["CaII_3969"], z=z, vmin=-300.0, vmax=300.0)
    flux = np.ones(wave.size)
    flux[3000] = 0.0
    out = build_hires_lsf(wave, win, setup=setup)(jnp.asarray(flux))
    tab = [r for r in _load_setup_lsf_table("hires") if r["setup"] == setup
           and r["wave_min_aa"] <= lam <= r["wave_max_aa"]]
    exp = tab[0]["fwhm_kms"] if tab else ref
    assert _measured_fwhm_kms(wave, out, 3000) == pytest.approx(exp, rel=0.01)


def test_xshooter_lsf_matches_explicit_gaussian_and_scale():
    wave = np.linspace(3240.0, 3330.0, 6000)
    win = LineWindowSet.uniform(tempnames=["FeII_2382"], z=0.390472, vmin=-500.0, vmax=500.0)
    rng = np.random.default_rng(1)
    flux = jnp.asarray(rng.uniform(0.5, 1.0, wave.size))
    row = [r for r in _load_setup_lsf_table("xshooter") if r["setup"] == "UVB_1.0_header"][0]
    assert row["fwhm_kms"] == pytest.approx(C_KMS / 5453.0, rel=1e-4)
    for scale in (1.0, 0.84):
        np.testing.assert_allclose(
            np.asarray(build_xshooter_lsf(wave, win, setup="UVB_1.0_header", fwhm_scale=scale)(flux)),
            np.asarray(build_gaussian_lsf(wave, win, fwhm_kms=scale * row["fwhm_kms"])(flux)),
            atol=1e-12)


def test_unknown_setup_and_instrument_raise():
    wave = np.linspace(4200.0, 4320.0, 4000)
    win = LineWindowSet.uniform(tempnames=["CaII_3934"], z=0.08292, vmin=-300.0, vmax=300.0)
    with pytest.raises(ValueError, match="unknown setup"):
        build_hires_lsf(wave, win, setup="nope")
    with pytest.raises(ValueError, match="unknown instrument"):
        build_optical_lsf("uves", wave, win)


def test_optical_lsf_dispatch_and_combine_with_uv():
    """build_optical_lsf('hires') == build_hires_lsf; combining with a COS LSF keeps both parts."""
    z = 0.08292
    uv = np.linspace(1480.0, 1575.0, 3000)
    opt = np.linspace(4245.0, 4310.0, 6000)
    wave = np.concatenate([uv, opt])
    win_uv = LineWindowSet.uniform(tempnames=["SiII_1526"], z=0.0, vmin=-300.0, vmax=300.0)
    win_opt = LineWindowSet.uniform(tempnames=["CaII_3934", "CaII_3969"], z=z, vmin=-300.0, vmax=300.0)
    rng = np.random.default_rng(2)
    flux = jnp.asarray(rng.uniform(0.5, 1.0, wave.size))
    a = build_optical_lsf("hires", wave, win_opt, setup=HIRES_J1553)
    b = build_hires_lsf(wave, win_opt, setup=HIRES_J1553)
    np.testing.assert_allclose(np.asarray(a(flux)), np.asarray(b(flux)), atol=0)
    # windows narrower than each slice, so the COS and HIRES chunks do not touch (touching chunks are merged
    # by tahr.lsf keeping the first kernel -- [private notes] refuses that layout)
    win_uv = LineWindowSet.uniform(tempnames=["SiII_1526"], z=0.0, vmin=-150.0, vmax=150.0)
    win_opt = LineWindowSet.uniform(tempnames=["CaII_3934"], z=z, vmin=-150.0, vmax=150.0)
    a_uv = build_instrument_lsf(wave, win_uv)
    b = build_hires_lsf(wave, win_opt, setup=HIRES_J1553)
    joint = combine_instrument_lsfs(a_uv, b)
    assert len(joint.kernel_lengths) == 2
    np.testing.assert_allclose(np.asarray(joint(flux))[3000:], np.asarray(b(flux))[3000:], atol=1e-12)


def test_new_optical_catalog_rows_and_old_rows_unchanged():
    new = {"MgII_2796": 2796.35427, "MgII_2803": 2803.53149, "MgI_2852": 2852.96328, "MnII_2576": 2576.877,
           "MnII_2594": 2594.499, "MnII_2606": 2606.462, "TiII_3073": 3073.8633, "TiII_3242": 3242.9184,
           "NaI_3303.3": 3303.369, "NaI_3303.9": 3303.978, "FeI_3720": 3720.9928}
    for k, v in new.items():
        assert CATALOG.df.loc[k, "lam0_aa"] == pytest.approx(v, abs=1e-6)
    # the pre-existing hand-added rows keep their (UV) meaning
    assert CATALOG.df.loc["MgII_1239", "lam0_aa"] == pytest.approx(1239.9253)
    assert CATALOG.df.loc["CaII_3934", "lam0_aa"] == pytest.approx(3934.775)
    assert CATALOG.df.index.is_unique
