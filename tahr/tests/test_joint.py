"""Tests for joint fits over several datasets sharing one set of absorbers
(tahr.joint.JointPipeline).

The motivating case is FUSE: two LiF channels observe the same wavelengths with
different zero points, LSFs and flux calibrations. The tests mirror it with a
reference dataset (Ly-alpha, no offset -- plays COS) and two OVERLAPPING channels
(Ly-beta + O VI 1032, each with its own fitted offset, continuum and LSF).
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tahr import (
    AbsorptionPipeline,
    ContinuumMosaic,
    ContinuumPrior,
    IdentityLSF,
    LineWindowSet,
    Spectrum,
    build_voigt_absorber,
    build_wave_offset,
    least_squares_fit,
    make_joint_pipeline,
    physical_summary,
)
from tahr._params import walk_param_specs
from tahr.bijectors import bounded_inv
from tahr.continuum import piece_from_spectrum
from tahr.lsf import build_gaussian_lsf
from tahr.mcmc.axis import x_to_y
from tahr.mcmc.problem import build_problem

_LYA, _LYB, _OVI = 1215.6701, 1025.7223, 1031.9261
_BOUNDS = {"N": (1e10, 1e18), "v": (-80.0, 80.0), "T": (1e3, 1e6), "b_other": (0.0, 60.0)}


def _absorber(v=0.0, logN_HI=14.3, logN_OVI=13.9):
    return build_voigt_absorber(
        line_tempnames=["HI_1215", "HI_1025", "OVI_1031"], z=0.0,
        broadening_spec={"kind": "thermal", "T_initial": 2e4, "b_other_initial": 12.0},
        N_initial={"HI": 10.0 ** logN_HI, "OVI": 10.0 ** logN_OVI}, v_initial=v,
        bounds=_BOUNDS)


def _ref_wave():
    return np.linspace(1206.0, 1225.0, 1400)


def _chan_wave(phase=0.0):
    return 1018.0 + 0.013 * (np.arange(1400) + phase)        # 1018 - 1036 A


def _win_ref():
    return LineWindowSet.uniform(tempnames=["HI_1215"], z=0.0, vmin=-500.0, vmax=500.0)


def _win_chan():
    return LineWindowSet.uniform(tempnames=["HI_1025", "OVI_1031"], z=0.0, vmin=-500.0, vmax=500.0)


def _piece(wave, rest, coefs, vdom=(-600.0, 600.0)):
    p = piece_from_spectrum(
        Spectrum.from_arrays(wave, np.ones_like(wave), np.full_like(wave, 0.01)),
        rest_wavelength_aa=rest, z=0.0, velocity_domain_kms=vdom, n_interior_knots=3)
    raw = bounded_inv(jnp.asarray(np.asarray(coefs, float)), *[float(b) for b in p.coef_bounds])
    return eqx.tree_at(lambda q: q.knot_coef_raw, p, jnp.asarray(raw))


def _chan_continuum(wave, coefs_b, coefs_o):
    return ContinuumMosaic(pieces=(_piece(wave, _LYB, coefs_b, (-600.0, 300.0)),
                                   _piece(wave, _OVI, coefs_o, (-300.0, 600.0))))


def _observe(view, wave, noise, seed):
    clean = np.asarray(view._call_chunked(jnp.asarray(wave))
                       if not isinstance(view.lsf, IdentityLSF) else view(jnp.asarray(wave)))
    rng = np.random.default_rng(seed)
    sig = np.full_like(wave, noise)
    return Spectrum.from_arrays(wave, clean + rng.normal(0, sig), sig)


def _three_dataset_truth(dv_a=12.0, dv_b=-20.0, shared=False, lsf=True):
    """ref (HI_1215, no offset) + two overlapping channels A, B (HI_1025 + O VI)."""
    wr, wa, wb = _ref_wave(), _chan_wave(0.0), _chan_wave(0.5)
    if lsf:
        lsfs = (build_gaussian_lsf(wr, _win_ref(), fwhm_kms=16.0),
                build_gaussian_lsf(wa, _win_chan(), fwhm_kms=20.0),
                build_gaussian_lsf(wb, _win_chan(), fwhm_kms=24.0))
    else:
        lsfs = (None, None, None)
    conts = (None,
             _chan_continuum(wa, (1.03, 0.98, 1.02, 0.99, 1.01), (1.0, 1.02, 0.97, 1.01, 0.99)),
             _chan_continuum(wb, (0.97, 1.01, 0.99, 1.03, 0.98), (1.01, 0.99, 1.02, 0.98, 1.0)))
    if shared:
        offs = (build_wave_offset("lif_dv", 900.0, 1100.0, dv_init=dv_a),)
        by = ((), ("lif_dv",), ("lif_dv",))
    else:
        offs = (build_wave_offset("cha_dv", 900.0, 1100.0, dv_init=dv_a),
                build_wave_offset("chb_dv", 900.0, 1100.0, dv_init=dv_b))
        by = ((), ("cha_dv",), ("chb_dv",))
    truth = make_joint_pipeline((_absorber(),), labels=("ref", "chA", "chB"), continua=conts,
                                lsfs=lsfs, wave_offsets=offs, offsets_by_dataset=by)
    spectra = [_observe(truth.view(k), w, n, s)
               for k, (w, n, s) in enumerate([(wr, 0.02, 1), (wa, 0.04, 2), (wb, 0.04, 3)])]
    windows = [_win_ref(), _win_chan(), _win_chan()]
    return truth, spectra, windows


def _start_from(truth, v=5.0, logN=(14.0, 13.6), dv=0.0):
    """Same structure as ``truth`` with perturbed absorber and zeroed offsets."""
    offs = tuple(build_wave_offset(o.name, o.lo_aa, o.hi_aa, dv_init=dv)
                 for o in truth.wave_offsets)
    return eqx.tree_at(lambda p: (p.absorbers, p.wave_offsets), truth,
                       ((_absorber(v=v, logN_HI=logN[0], logN_OVI=logN[1]),), offs))


# ---------------------------------------------------------------------------------- (0)

def test_flat_order_and_global_piece_numbers():
    truth, _, _ = _three_dataset_truth()
    specs = walk_param_specs(truth)
    names = [s.name for s in specs]
    # absorber block first, offsets last, continuum pieces numbered GLOBALLY
    assert names[0].startswith("absorber_0_")
    assert names[-2:] == ["cha_dv", "chb_dv"]
    pieces = sorted({n.split("_")[1] for n in names if n.startswith("continuum_")}, key=int)
    assert pieces == ["0", "1", "2", "3"]           # chA: 0,1 ; chB: 2,3
    # spec order == equinox leaf order of the trainable tree
    filt = jax.tree_util.tree_map(eqx.is_inexact_array, truth)
    trainable, _ = eqx.partition(truth, filt)
    assert sum(int(np.size(x)) for x in jax.tree_util.tree_leaves(trainable)) == len(specs)
    # every selector points at the leaf of the right dataset
    s = next(s for s in specs if s.name == "continuum_2_coef0")
    assert s.select(truth) is truth.continua[2].pieces[0].knot_coef_raw


def test_make_joint_pipeline_validates():
    a = (_absorber(),)
    off = build_wave_offset("x_dv", 900.0, 1100.0)
    with pytest.raises(ValueError, match="no dataset"):
        make_joint_pipeline(a, labels=("p", "q"), continua=(None, None), lsfs=(None, None),
                            wave_offsets=(off,))
    with pytest.raises(ValueError, match="unknown offset"):
        make_joint_pipeline(a, labels=("p",), continua=(None,), lsfs=(None,),
                            offsets_by_dataset=(("y_dv",),))
    with pytest.raises(ValueError, match="unique"):
        make_joint_pipeline(a, labels=("p", "p"), continua=(None, None), lsfs=(None, None))
    jp = make_joint_pipeline(a, labels=("p",), continua=(None,), lsfs=(None,))
    with pytest.raises(TypeError, match="view"):
        jp(jnp.ones(3))
    with pytest.raises(TypeError, match="SEQUENCE"):
        least_squares_fit(jp, Spectrum.from_arrays(_ref_wave(), np.ones(1400), np.ones(1400)),
                          [_win_ref()])


# ---------------------------------------------------------------------------------- (i)

def _single_case():
    wave = _chan_wave()
    win = _win_chan()
    lsf = build_gaussian_lsf(wave, win, fwhm_kms=20.0)
    cont = _chan_continuum(wave, (1.03, 0.98, 1.02, 0.99, 1.01), (1.0, 1.02, 0.97, 1.01, 0.99))
    pipe = AbsorptionPipeline(absorbers=(_absorber(),), continuum=cont, lsf=lsf)
    spec = _observe(pipe, wave, 0.03, 7)
    start = eqx.tree_at(lambda p: p.absorbers, pipe, (_absorber(v=4.0, logN_HI=14.1),))
    joint = make_joint_pipeline(start.absorbers, labels=("only",), continua=(start.continuum,),
                                lsfs=(start.lsf,))
    return start, joint, spec, win


def test_one_dataset_joint_reproduces_single_lm():
    single, joint, spec, win = _single_case()
    kw = dict(marginalize_continuum=True, continuum_prior=ContinuumPrior(sigma_frac=0.08),
              max_steps=60)
    rs = least_squares_fit(single, spec, win, **kw)
    rj = least_squares_fit(joint, [spec], [win], **kw)
    ss, sj = physical_summary(rs), physical_summary(rj)
    assert set(ss) == set(sj)
    for k in ss:
        assert sj[k]["value"] == pytest.approx(ss[k]["value"], rel=1e-9, abs=1e-12), k
        assert sj[k]["sigma"] == pytest.approx(ss[k]["sigma"], rel=1e-6, abs=1e-12), k
    assert rj.final_loss == pytest.approx(rs.final_loss, rel=1e-12)
    assert rj.n_steps == rs.n_steps
    np.testing.assert_allclose(rj.continuum_coef_hat, rs.continuum_coef_hat, rtol=1e-9)


def test_one_dataset_joint_reproduces_single_logposterior():
    single, joint, spec, win = _single_case()
    kw = dict(marginalize_continuum=True, continuum_prior=ContinuumPrior(sigma_frac=0.08))
    ps = build_problem(single, spec, win, **kw)
    pj = build_problem(joint, [spec], [win], **kw)
    assert ps.param_names == pj.param_names
    rng = np.random.default_rng(0)
    for _ in range(5):
        y = ps.y_init + 0.3 * rng.standard_normal(ps.n_params)
        a = float(ps.log_posterior_from_y(jnp.asarray(y)))
        b = float(pj.log_posterior_from_y(jnp.asarray(y)))
        assert b == pytest.approx(a, rel=1e-12, abs=1e-9)


# --------------------------------------------------------------------------- (ii)+(iv)

def test_disjoint_split_reproduces_single_spectrum():
    """Two DISJOINT datasets == one spectrum holding both: identical log-likelihood,
    identical conditional continuum (block-diagonal marginal == dense marginal)."""
    wr, wc = _ref_wave(), _chan_wave()
    w_all = np.concatenate([wc, wr])
    cont_ref = ContinuumMosaic(pieces=(_piece(wr, _LYA, (1.02, 0.99, 1.01, 0.98, 1.0)),))
    cont_ch = ContinuumMosaic(pieces=(_piece(wc, _LYB, (1.03, 0.98, 1.02, 0.99, 1.01)),))
    win_ch = LineWindowSet.uniform(tempnames=["HI_1025"], z=0.0, vmin=-500.0, vmax=500.0)
    single = AbsorptionPipeline(
        absorbers=(_absorber(),),
        continuum=ContinuumMosaic(pieces=cont_ch.pieces + cont_ref.pieces), lsf=IdentityLSF())
    rng = np.random.default_rng(5)
    clean = np.asarray(single(jnp.asarray(w_all)))
    spec_all = Spectrum.from_arrays(w_all, clean + rng.normal(0, 0.02, w_all.size),
                                    np.full(w_all.size, 0.02))
    n_c = len(wc)
    spec_ch = Spectrum.from_arrays(wc, spec_all.flux[:n_c], spec_all.sigma[:n_c])
    spec_ref = Spectrum.from_arrays(wr, spec_all.flux[n_c:], spec_all.sigma[n_c:])
    win_all = LineWindowSet(windows=tuple(win_ch.windows) + tuple(_win_ref().windows))
    joint = make_joint_pipeline((_absorber(),), labels=("ch", "ref"),
                                continua=(cont_ch, cont_ref), lsfs=(None, None))
    kw = dict(marginalize_continuum=True, continuum_prior=ContinuumPrior(sigma_frac=0.08))
    ps = build_problem(single, spec_all, win_all, **kw)
    pj = build_problem(joint, [spec_ch, spec_ref], [win_ch, _win_ref()], **kw)
    assert ps.param_names == pj.param_names
    rng = np.random.default_rng(1)
    for _ in range(4):
        x = ps.x_init.copy()
        y = np.asarray(x_to_y(jnp.asarray(x), ps.lo_axis, ps.hi_axis)) \
            + 0.2 * rng.standard_normal(ps.n_params)
        xx = ps.y_to_x_full(jnp.asarray(y))
        a = float(ps.log_likelihood_from_x(xx))
        b = float(pj.log_likelihood_from_x(xx))
        assert b == pytest.approx(a, rel=1e-11, abs=1e-8)
        ca, La = ps.extras["marginal"]["conditional_c_from_x"](xx)
        cb, Lb = pj.extras["marginal"]["conditional_c_from_x"](xx)
        np.testing.assert_allclose(np.asarray(cb), np.asarray(ca), rtol=1e-9, atol=1e-12)
        Ca = np.linalg.inv(np.asarray(La) @ np.asarray(La).T)
        Cb = np.linalg.inv(np.asarray(Lb) @ np.asarray(Lb).T)
        np.testing.assert_allclose(Cb, Ca, rtol=1e-7, atol=1e-14)
    assert pj.extras["marginal"]["coef_names"] == ps.extras["marginal"]["coef_names"]


# ---------------------------------------------------------------------------------- (iii)

def test_overlapping_channels_recover_offsets_and_columns():
    truth, spectra, windows = _three_dataset_truth(dv_a=12.0, dv_b=-20.0)
    kw = dict(marginalize_continuum=True, continuum_prior=ContinuumPrior(sigma_frac=0.08),
              max_steps=300)
    res = least_squares_fit(_start_from(truth), spectra, windows, **kw)
    s = physical_summary(res)
    assert res.converged
    assert s["cha_dv"]["value"] == pytest.approx(12.0, abs=3 * s["cha_dv"]["sigma"] + 1.0)
    assert s["chb_dv"]["value"] == pytest.approx(-20.0, abs=3 * s["chb_dv"]["sigma"] + 1.0)
    assert abs(s["absorber_0_v"]["value"]) < 3 * s["absorber_0_v"]["sigma"] + 1.0
    assert np.log10(s["absorber_0_N_OVI"]["value"]) == pytest.approx(13.9, abs=0.1)
    assert np.log10(s["absorber_0_N_HI"]["value"]) == pytest.approx(14.3, abs=0.1)
    # one VarPro block per channel, globally named
    assert res.continuum_coef_names[0] == "continuum_0_coef0"
    assert res.continuum_coef_names[-1] == "continuum_3_coef4"


def test_second_channel_shrinks_the_column_error_like_sqrt2():
    """Adding an equally noisy second channel of the same line ~sqrt(2)-shrinks the
    error on the column only that line constrains (O VI), even with its offset FREE."""
    truth, spectra, windows = _three_dataset_truth(dv_a=12.0, dv_b=-20.0)
    kw = dict(marginalize_continuum=True, continuum_prior=ContinuumPrior(sigma_frac=0.08),
              max_steps=300)
    both = physical_summary(least_squares_fit(_start_from(truth), spectra, windows, **kw))
    one_truth = make_joint_pipeline(
        truth.absorbers, labels=("ref", "chA"), continua=truth.continua[:2],
        lsfs=truth.lsfs[:2], wave_offsets=truth.wave_offsets[:1],
        offsets_by_dataset=((), ("cha_dv",)))
    one = physical_summary(least_squares_fit(_start_from(one_truth), spectra[:2],
                                             windows[:2], **kw))
    ratio = one["absorber_0_N_OVI"]["sigma"] / both["absorber_0_N_OVI"]["sigma"]
    assert 1.2 < ratio < 1.7, ratio


# ---------------------------------------------------------------------------------- (v)

@pytest.mark.parametrize("marg", [True, False])
def test_fastlike_twin_matches_joint_jax(marg):
    from tahr.fastlike.model import JointNumpyLogPosterior
    from tahr.mcmc.backends import freeze_joint_model_spec

    truth, spectra, windows = _three_dataset_truth()
    kw = (dict(marginalize_continuum=True, continuum_prior=ContinuumPrior(sigma_frac=0.08))
          if marg else dict(sample_continuum_loc=False))
    prob = build_problem(truth, spectra, windows, **kw)
    spec = freeze_joint_model_spec(prob, truth, spectra, windows, verify=True)
    twin = JointNumpyLogPosterior(spec)
    rng = np.random.default_rng(3)
    ys = prob.y_init[None, :] + 0.2 * rng.standard_normal((6, prob.n_params))
    got = twin(ys)
    want = np.array([float(prob.log_posterior_from_y(jnp.asarray(y))) for y in ys])
    np.testing.assert_allclose(got, want, rtol=0, atol=0.05)
    # the offsets are LIVE in the twin (not wired in but inert)
    i = list(prob.param_names).index("chb_dv")
    x = prob.x_init.copy()
    lp = []
    for dv in (-20.0, 20.0):
        x[i] = dv
        lp.append(float(twin(np.asarray(x_to_y(jnp.asarray(x), prob.lo_axis, prob.hi_axis)))))
    assert lp[0] > lp[1] + 5.0


def test_pool_backend_matches_serial_for_joint():
    from tahr.fastlike import NumpyPoolBackend
    from tahr.fastlike.model import JointNumpyLogPosterior
    from tahr.mcmc.backends import freeze_joint_model_spec

    truth, spectra, windows = _three_dataset_truth()
    prob = build_problem(truth, spectra, windows, marginalize_continuum=True,
                         continuum_prior=ContinuumPrior(sigma_frac=0.08))
    spec = freeze_joint_model_spec(prob, truth, spectra, windows)
    rng = np.random.default_rng(4)
    ys = prob.y_init[None, :] + 0.1 * rng.standard_normal((8, prob.n_params))
    with NumpyPoolBackend(spec, n_processes=2) as pool:
        out = pool(ys)
    np.testing.assert_allclose(out, JointNumpyLogPosterior(spec)(ys), rtol=1e-9, atol=1e-6)


def test_mcmc_fit_runs_on_a_joint_pipeline():
    """Smoke: both backends sample a JointPipeline and agree on the starting point."""
    from tahr import mcmc_fit

    truth, spectra, windows = _three_dataset_truth(lsf=False)
    kw = dict(marginalize_continuum=True, continuum_prior=ContinuumPrior(sigma_frac=0.08),
              sample_continuum_loc=False, n_walkers=24, n_steps=6, burn=2, progress=False,
              continuum_draws=4)
    r_jax = mcmc_fit(truth, spectra, windows, backend="jax", **kw)
    r_pool = mcmc_fit(truth, spectra, windows, backend="pool", n_processes=2, **kw)
    assert set(r_jax.samples_physical) == set(r_pool.samples_physical)
    assert "chb_dv" in r_jax.samples_physical
    assert r_jax.continuum_samples is not None
    assert set(r_jax.continuum_samples) == {f"continuum_{p}_coef{k}"
                                            for p in range(4) for k in range(5)}


# ---------------------------------------------------------------------------------- (vi)

def test_offset_shared_by_two_datasets_is_one_parameter():
    truth, spectra, windows = _three_dataset_truth(dv_a=15.0, shared=True)
    names = [s.name for s in walk_param_specs(truth)]
    assert names.count("lif_dv") == 1
    res = least_squares_fit(_start_from(truth), spectra, windows, max_steps=300,
                            marginalize_continuum=True,
                            continuum_prior=ContinuumPrior(sigma_frac=0.08))
    s = physical_summary(res)
    assert s["lif_dv"]["value"] == pytest.approx(15.0, abs=3 * s["lif_dv"]["sigma"] + 1.0)
    # both channels see the one offset
    assert res.pipeline.view(1).wave_offsets[0] is res.pipeline.view(2).wave_offsets[0]


def test_save_fit_result_writes_one_model_per_dataset(tmp_path):
    from tahr import save_fit_result

    truth, spectra, windows = _three_dataset_truth()
    res = least_squares_fit(_start_from(truth), spectra, windows, max_steps=40,
                            marginalize_continuum=True)
    out = save_fit_result(res, spectra, windows, str(tmp_path))
    for lab in ("ref", "chA", "chB"):
        d = np.load(tmp_path / f"tahr_{lab}_model.npz")
        assert d["model"].shape == d["wave"].shape
    assert set(out["datasets"]) == {"ref", "chA", "chB"}
    assert out["n_pixels_in_mask"] == sum(v["n_pixels_in_mask"] for v in out["datasets"].values())


def test_plot_joint_line_panels_overlays_every_covering_dataset(tmp_path):
    import matplotlib
    matplotlib.use("Agg")
    from tahr import plot_joint_line_panels

    truth, spectra, windows = _three_dataset_truth()
    fig = plot_joint_line_panels(truth, spectra, windows, tempnames=["HI_1215", "HI_1025", "OVI_1031"],
                                 z=0.0, bin_by=3, save_path=str(tmp_path / "j.png"))
    axes = fig.axes
    # HI_1215: ref only; HI_1025 and O VI: both channels
    assert [len(ax.get_legend().get_texts()) for ax in axes[:3]] == [1, 2, 2]
    assert (tmp_path / "j.png").exists()


def test_ranked_covariance_keeps_parameter_alignment_under_varpro():
    """REGRESSION (single pipeline): with marginalize_continuum + a reparameterizing
    constraint, the seed->column covariance push-forward flattened EVERY inexact leaf
    (incl. the VarPro-solved coefficients), so cov_raw outgrew the parameter vector and
    parameters after the first continuum piece (knot locations, wave offsets) read the
    wrong rows -- a wave offset's sigma came out exactly 0. A rank that is already
    satisfied must leave every sigma unchanged."""
    from tahr import ColumnRank
    wave, win = _chan_wave(), _win_chan()
    lsf = build_gaussian_lsf(wave, win, fwhm_kms=20.0)
    cont = _chan_continuum(wave, (1.03, 0.98, 1.02, 0.99, 1.01), (1.0, 1.02, 0.97, 1.01, 0.99))
    a0 = _absorber(v=-25.0, logN_HI=14.0, logN_OVI=13.5)
    a1 = _absorber(v=25.0, logN_HI=14.3, logN_OVI=13.8)
    truth = AbsorptionPipeline(absorbers=(a0, a1), continuum=cont, lsf=lsf,
                               wave_offsets=(build_wave_offset("o_dv", 1029.0, 1036.0,
                                                               dv_init=8.0),))
    spec = _observe(truth, wave, 0.02, 11)
    kw = dict(marginalize_continuum=True, continuum_prior=ContinuumPrior(sigma_frac=0.08),
              max_steps=200)
    r0 = least_squares_fit(truth, spec, win, **kw)
    r1 = least_squares_fit(r0.pipeline, spec, win, **kw,
                           constraints=[ColumnRank(ions=("HI", "OVI"), components=(0, 1))])
    assert r1.cov_raw.shape[0] == len(walk_param_specs(r1.pipeline)) - sum(
        1 for s in walk_param_specs(r1.pipeline) if s.kind == "continuum_coef")
    s0, s1 = physical_summary(r0), physical_summary(r1)
    for k in ("o_dv", "continuum_1_loc0", "absorber_1_v"):
        assert s1[k]["sigma"] == pytest.approx(s0[k]["sigma"], rel=0.05), k


@pytest.mark.parametrize("lsf", [True, False])
def test_joint_lm_modes_reproduce_the_reference(lsf, monkeypatch, caplog):
    """The joint LM residual (every dataset's block on its view) under the dense and
    block-sparse Jacobians + the restricted evaluation vs the reference (optimistix
    linearizing the full-grid model, eager post-fit): same steps and termination,
    parameters / ĉ equal to rounding. Covers per-dataset plans with the chunked and
    identity LSFs, a dataset without a continuum, and wave offsets (every absorber's
    tau depends on them: the block-sparse rule's global index set)."""
    import logging
    import tahr.fit as F
    import tahr.restricted as R
    truth, spectra, windows = _three_dataset_truth(lsf=lsf)
    start = _start_from(truth)
    kw = dict(marginalize_continuum=True, continuum_prior=ContinuumPrior(sigma_frac=0.08),
              max_steps=200)

    def vec(res):
        filt = F._apply_absorber_freezes(
            jax.tree_util.tree_map(eqx.is_inexact_array, res.pipeline), res.pipeline)
        filt = F._mask_continuum_coef_leaves(filt, res.pipeline)
        return np.asarray(F._flatten_trainable(eqx.filter(res.pipeline, filt)))

    monkeypatch.setattr(F, "_LM_JACOBIAN", "linearize")
    monkeypatch.setattr(R, "ENABLED", False)
    ref = least_squares_fit(start, spectra, windows, **kw)
    monkeypatch.setattr(F, "_LM_JACOBIAN", "auto")
    monkeypatch.setattr(R, "ENABLED", True)
    with caplog.at_level(logging.DEBUG, logger="tahr.fit"):
        res = least_squares_fit(start, spectra, windows, **kw)
    assert "Jacobian blocksparse, restricted plans [True, True, True]" in caplog.text
    assert (res.n_steps, res.termination_reason) == (ref.n_steps, ref.termination_reason)
    assert res.final_loss == pytest.approx(ref.final_loss, rel=1e-12)
    th = vec(ref)
    assert np.max(np.abs(vec(res) - th)) <= 1e-8 * np.max(np.abs(th))
    np.testing.assert_allclose(res.continuum_coef_hat, ref.continuum_coef_hat, atol=1e-10)
    np.testing.assert_allclose(res.continuum_coef_cov, ref.continuum_coef_cov, rtol=1e-8,
                               atol=1e-15)
    assert res.continuum_coef_names == ref.continuum_coef_names
    assert res.jacobian.shape == ref.jacobian.shape
    np.testing.assert_allclose(res.jacobian, ref.jacobian, rtol=0,
                               atol=1e-8 * np.max(np.abs(ref.jacobian)))
    s_ref, s_new = physical_summary(ref), physical_summary(res)
    for k in s_ref:
        assert s_new[k]["sigma"] == pytest.approx(s_ref[k]["sigma"], rel=1e-6, abs=1e-12), k


def test_joint_lm_with_one_dataset_on_the_full_grid(monkeypatch, caplog):
    """One dataset's plan declined (as for an LSF geometry the plan does not cover): that
    dataset keeps the full-grid rows, the others stay restricted, and "auto" falls back
    to the dense Jacobian (no tau entry point for the declined dataset)."""
    import logging
    import tahr.fit as F
    import tahr.restricted as R
    truth, spectra, windows = _three_dataset_truth(lsf=True)
    start = _start_from(truth)
    kw = dict(marginalize_continuum=True, continuum_prior=ContinuumPrior(sigma_frac=0.08),
              max_steps=200)
    monkeypatch.setattr(F, "_LM_JACOBIAN", "linearize")
    monkeypatch.setattr(R, "ENABLED", False)
    ref = least_squares_fit(start, spectra, windows, **kw)
    monkeypatch.setattr(F, "_LM_JACOBIAN", "auto")
    monkeypatch.setattr(R, "ENABLED", True)
    build = R.build_restricted_plan
    n_built = []

    def declines_second(*a, **k):
        n_built.append(1)
        return None if len(n_built) == 2 else build(*a, **k)

    monkeypatch.setattr(R, "build_restricted_plan", declines_second)
    with caplog.at_level(logging.DEBUG, logger="tahr.fit"):
        res = least_squares_fit(start, spectra, windows, **kw)
    assert "Jacobian dense, restricted plans [True, False, True]" in caplog.text
    assert (res.n_steps, res.termination_reason) == (ref.n_steps, ref.termination_reason)
    assert res.final_loss == pytest.approx(ref.final_loss, rel=1e-12)
    np.testing.assert_allclose(res.continuum_coef_hat, ref.continuum_coef_hat, atol=1e-10)
    s_ref, s_new = physical_summary(ref), physical_summary(res)
    for k in s_ref:
        assert s_new[k]["value"] == pytest.approx(s_ref[k]["value"], rel=1e-8, abs=1e-10), k
