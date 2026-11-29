"""Observation terms and the readers that build a SystemObs."""

from __future__ import annotations

import json

import numpy as np
import pytest
from scipy.stats import norm

from tahr.cloudy.observations import (
    ComponentObs,
    Detection,
    JointSampleObs,
    LowerLimit,
    Predicted,
    Range,
    SampleObs,
    SystemObs,
    UpperLimit,
    from_table,
    from_tahr_mcmc,
    merge_table,
    parse_prior_box,
)


def test_detection_symmetric_and_asymmetric():
    d = Detection(14.0, 0.1)
    x = np.linspace(13.5, 14.5, 11)
    np.testing.assert_allclose(d.log_prob(x), norm.logpdf(x, 14.0, 0.1))
    a = Detection(14.0, 0.1, 0.3)
    assert a.log_prob(np.array([13.9]))[0] == pytest.approx(-0.5 - np.log(0.2) - 0.5 * np.log(2 * np.pi))
    assert a.log_prob(np.array([14.3]))[0] == pytest.approx(-0.5 - np.log(0.2) - 0.5 * np.log(2 * np.pi))
    assert a.summary == {"value": 14.0, "lo": 13.9, "hi": 14.3, "lo2": 13.8, "hi2": 14.6}
    with pytest.raises(ValueError):
        Detection(14.0, 0.0)


def test_limits():
    up = UpperLimit(13.0, sigma_dex=0.1)
    x = np.array([11.0, 12.8, 13.0, 13.2, 15.0])
    lp = up.log_prob(x)
    assert np.all(np.diff(lp) <= 0)
    assert lp[0] == pytest.approx(0.0, abs=1e-6) and lp[2] == pytest.approx(np.log(0.5))
    assert lp[-1] < -100
    lo = LowerLimit(13.0, sigma_dex=0.1)
    np.testing.assert_allclose(lo.log_prob(x), up.log_prob(26.0 - x))
    hard = UpperLimit(13.0, hard=True)
    assert list(hard.log_prob(x)) == [0.0, 0.0, 0.0, -np.inf, -np.inf]
    assert up.kind == "upper" and lo.kind == "lower" and up.summary["hi"] == 13.0


def test_range_flat_inside_soft_edges():
    r = Range(15.0, 18.0)
    assert r.kind == "range" and r.sigma_dex == 0.05
    np.testing.assert_allclose(r.log_prob(np.linspace(15.3, 17.7, 9)), 0.0, atol=1e-6)
    np.testing.assert_allclose(r.log_prob(np.array([15.0, 18.0])), np.log(0.5), atol=1e-6)  # -0.69 at an edge
    d = np.array([0.1, 0.2, 0.5])  # 2, 4 and 10 sigma outside
    below, above = r.log_prob(15.0 - d), r.log_prob(18.0 + d)
    np.testing.assert_allclose(below, above)
    np.testing.assert_allclose(below, norm.logcdf(-d / 0.05), rtol=1e-6)
    assert below[0] < -3.7 and below[1] < -10 and below[2] < -50
    # soft: far outside is very unlikely but finite, so jittered walkers can climb back in
    assert np.all(np.isfinite(r.log_prob(np.array([0.0, 30.0]))))
    assert r.summary == {"value": 16.5, "lo": 15.0, "hi": 18.0}
    for bad in ((16.0, 15.0), (15.0, 15.0), (15.0, np.inf)):
        with pytest.raises(ValueError):
            Range(*bad)
    with pytest.raises(ValueError):
        Range(15.0, 16.0, sigma_dex=0.0)


def test_range_serialization_roundtrip():
    r = Range(15.0, 18.0, sigma_dex=0.1)
    d = json.loads(json.dumps(r.to_dict()))
    assert d == {"kind": "range", "value": 16.5, "lo": 15.0, "hi": 18.0, "sigma_dex": 0.1}
    assert Range(d["lo"], d["hi"], sigma_dex=d["sigma_dex"]) == r
    obs = SystemObs("X", 0.1, [ComponentObs("c0", {"HI": r, "CIV": UpperLimit(13.0)})])
    payload = json.loads(json.dumps(obs.to_dict()))
    assert payload["components"][0]["ions"]["HI"] == d
    assert "HI in [15.00,18.00] (flat)" in obs.describe()


def test_sample_obs_matches_gaussian():
    rng = np.random.default_rng(0)
    s = rng.normal(14.2, 0.15, 40_000)
    obs = SampleObs(s)
    x = np.linspace(13.85, 14.55, 15)
    np.testing.assert_allclose(obs.log_prob(x), norm.logpdf(x, 14.2, 0.15), atol=0.08)
    assert obs.summary["value"] == pytest.approx(14.2, abs=0.01)
    assert obs.summary["lo"] == pytest.approx(14.05, abs=0.01)
    assert obs.summary["lo2"] == pytest.approx(13.9, abs=0.01) and obs.summary["hi2"] == pytest.approx(14.5, abs=0.01)
    # smooth, finite and decreasing beyond the table
    far = obs.log_prob(np.array([obs.x_hi - 0.01, obs.x_hi + 0.5, obs.x_hi + 2.0]))
    assert np.all(np.isfinite(far)) and far[0] > far[1] > far[2]
    with pytest.raises(ValueError):
        SampleObs(np.array([1.0, 2.0]))
    d = obs.to_dict()
    assert d["kind"] == "samples" and d["n"] == 40_000


def test_joint_sample_obs_and_clamp():
    pytest.importorskip("sklearn")
    rng = np.random.default_rng(1)
    X = np.column_stack([rng.normal(14.0, 0.1, 30_000), rng.normal(13.0, 0.2, 30_000)])
    jt = JointSampleObs(X, ("HI", "CIV"), n_components=5)
    pts = np.array([[14.0, 13.0], [14.1, 12.8], [13.9, 13.3]])
    expected = norm.logpdf(pts[:, 0], 14.0, 0.1) + norm.logpdf(pts[:, 1], 13.0, 0.2)
    np.testing.assert_allclose(jt.log_prob(pts), expected, atol=0.15)
    clamped = JointSampleObs(X, ("HI", "CIV"), n_components=5, clamp={"CIV": "upper"})
    low = clamped.log_prob(np.array([[14.0, 11.0]]))[0]
    at_med = clamped.log_prob(np.array([[14.0, clamped.medians[1]]]))[0]
    assert low == pytest.approx(at_med)
    assert clamped.to_dict()["clamp"] == {"CIV": "upper"}
    with pytest.raises(KeyError):
        JointSampleObs(X, ("HI", "CIV"), n_components=2, clamp={"OVI": "upper"})


def test_predicted_and_component_validation():
    p = Predicted()
    assert np.all(p.log_prob(np.array([1.0, 2.0])) == 0.0)
    with pytest.raises(ValueError):
        ComponentObs("c", ions={"HI": Detection(14.0, 0.1)}, joint=JointSampleObs(np.random.default_rng(0).normal(size=(200, 2)), ("HI", "CIV"), n_components=1))


def test_parse_prior_box():
    assert parse_prior_box("Jeffreys/LogUniform(1e+10, 1e+16)") == (10.0, 16.0)
    assert parse_prior_box("Uniform(-3, 3)") == (-3.0, 3.0)
    with pytest.raises(ValueError):
        parse_prior_box("nothing")


def _write_tahr_dir(tmp_path, *, floor_hi=False):
    rng = np.random.default_rng(0)
    nw, ns = 8, 500
    samples = {
        "absorber_0_N_HI": rng.normal(15.0, 0.1, (nw, ns)),
        "absorber_0_N_SiII": 10.0 + np.abs(rng.normal(0.0, 0.3, (nw, ns))),  # railed at the 1e10 floor
        "absorber_0_N_SiIII": rng.normal(13.0, 0.05, (nw, ns)),
        "absorber_1_N_HI": rng.normal(14.0, 0.2, (nw, ns)),
        "absorber_1_v": rng.normal(0.0, 1.0, (nw, ns)),
        "absorber_2_N_OVI": rng.normal(14.3, 0.1, (nw, ns)),
    }
    params, prior = {}, {}
    for k, v in samples.items():
        q = np.quantile(v, [0.16, 0.5, 0.84])
        params[k] = {"is_log": "_N_" in k, "median": float(q[1]), "q16": float(q[0]), "q84": float(q[2]),
                     "mean": float(v.mean()), "std": float(v.std())}
        if "_N_HI" in k:
            prior[k] = "Jeffreys/LogUniform(1e+11, 1e+19)"
        elif "_N_" in k:
            prior[k] = "Jeffreys/LogUniform(1e+10, 1e+16)"
    mcmc = tmp_path / "mcmc"
    mcmc.mkdir()
    (mcmc / "tahr_mcmc.json").write_text(json.dumps({"params": params, "diagnostics": {"prior_spec": prior},
                                                     "n_walkers": nw, "n_steps": ns, "burn": 0, "sampler": "emcee", "wall_s": 1.0}))
    np.savez(mcmc / "tahr_mcmc_samples.npz", **samples)
    layout = tmp_path / "tahr.json"
    layout.write_text(json.dumps({"system": "TEST", "z": 0.25, "absorber_layout": [["cool", ["HI", "SiII", "SiIII"]], ["hi_only", ["HI"]], ["warm", ["OVI"]]]}))
    return mcmc, layout


def test_from_tahr_mcmc_with_samples(tmp_path):
    mcmc, layout = _write_tahr_dir(tmp_path)
    obs = from_tahr_mcmc(mcmc, layout_json=layout)
    assert obs.name == "TEST" and obs.z == 0.25
    assert obs.labels == ("cool", "hi_only", "warm")
    cool = obs.component("cool")
    assert isinstance(cool.ions["HI"], SampleObs) and isinstance(cool.ions["SiIII"], SampleObs)
    assert isinstance(cool.ions["SiII"], UpperLimit) and 10.2 < cool.ions["SiII"].logN < 11.0
    assert obs.component("hi_only").ion_names == ("HI",)
    assert obs.keys()[0] == ("cool", "HI") and set(obs.ions()) == {"HI", "SiII", "SiIII", "OVI"}
    sub = from_tahr_mcmc(mcmc, layout_json=layout, absorbers=[0, 2], ions=["HI", "OVI"])
    assert sub.labels == ("cool", "warm") and sub.component("cool").ion_names == ("HI",)
    assert "TEST" in obs.describe() and "SiII < " in obs.describe()


def test_from_tahr_mcmc_quantiles_only_and_joint(tmp_path):
    mcmc, layout = _write_tahr_dir(tmp_path)
    obs = from_tahr_mcmc(mcmc, z=0.25, use_samples=False, labels={0: "c0"})
    c0 = obs.component("c0")
    assert isinstance(c0.ions["HI"], Detection) and isinstance(c0.ions["SiII"], UpperLimit)
    assert obs.component("absorber_1").ion_names == ("HI",)
    pytest.importorskip("sklearn")
    jobs = from_tahr_mcmc(mcmc, layout_json=layout, joint=True, joint_kwargs={"n_components": 3})
    cool = jobs.component("cool")
    assert cool.joint is not None and cool.joint.ions == ("HI", "SiII", "SiIII")
    assert cool.joint.clamp == {"SiII": "upper"}
    assert cool.marginal_ions() == ()
    assert jobs.component("hi_only").joint is None


def _write_flatn_dir(tmp_path):
    """A chain with one flat-in-N non-detection (C II) and one flat-in-N DETECTION (N II, for promote)."""
    rng = np.random.default_rng(3)
    nw, ns = 16, 4000
    n = nw * ns
    # C II: null, sigma_N = 1e12 -> half-Gaussian in N, q95.45 = 2e12 (log 12.301)
    cii = np.log10(np.abs(rng.normal(0.0, 1e12, n)) + 1.0)
    # N II: a detection Gaussian in log N (13.0, 0.10) under a flat-N prior -> posterior * 10^x, i.e. shifted by
    # +ln10 * 0.1^2 = +0.023 dex; drawn exactly from that tilted Gaussian
    nii = rng.normal(13.0 + np.log(10.0) * 0.01, 0.10, n)
    samples = {"absorber_0_N_HI": rng.normal(15.0, 0.1, n).reshape(nw, ns),
               "absorber_0_N_CIII": rng.normal(13.2, 0.05, n).reshape(nw, ns),
               "absorber_0_N_CII": cii.reshape(nw, ns),
               "absorber_0_N_NII": nii.reshape(nw, ns)}
    params, prior = {}, {}
    for k, v in samples.items():
        q = np.quantile(v, [0.16, 0.5, 0.84])
        params[k] = {"is_log": True, "median": float(q[1]), "q16": float(q[0]), "q84": float(q[2])}
        prior[k] = "Uniform(1e+08, 1e+17)" if k.endswith(("CII", "NII")) else "Jeffreys/LogUniform(1e+10, 1e+19)"
    mcmc = tmp_path / "mcmc_flatn"
    mcmc.mkdir()
    (mcmc / "tahr_mcmc.json").write_text(json.dumps({"params": params, "diagnostics": {"prior_spec": prior}}))
    np.savez(mcmc / "tahr_mcmc_samples.npz", **samples)
    layout = tmp_path / "tahr_flatn.json"
    layout.write_text(json.dumps({"system": "FLATN", "z": 0.3,
                                  "absorber_layout": [["c0", ["HI", "CIII", "CII", "NII"]]]}))
    return mcmc, layout


def test_flat_n_columns_are_q9545_limits(tmp_path):
    mcmc, layout = _write_flatn_dir(tmp_path)
    obs = from_tahr_mcmc(mcmc, layout_json=layout)
    c0 = obs.component("c0")
    for ion in ("CII", "NII"):
        assert isinstance(c0.ions[ion], UpperLimit), ion
    assert c0.ions["CII"].logN == pytest.approx(np.log10(2e12), abs=0.01)
    # listing it as a ceiling (an old nondetections entry) must not move it to the 0.95 quantile
    ceil = from_tahr_mcmc(mcmc, layout_json=layout, ceiling_ions=("CII",)).component("c0").ions["CII"]
    assert ceil.logN == pytest.approx(c0.ions["CII"].logN)
    pytest.importorskip("sklearn")
    jobs = from_tahr_mcmc(mcmc, layout_json=layout, joint="system", joint_kwargs={"n_components": 2})
    assert set(jobs.joint.keys) == {("c0", "HI"), ("c0", "CIII")}
    assert isinstance(jobs.component("c0").ions["CII"], UpperLimit)


def test_promote_undoes_the_flat_n_prior(tmp_path):
    mcmc, layout = _write_flatn_dir(tmp_path)
    obs = from_tahr_mcmc(mcmc, layout_json=layout, promote=("c0/NII",))
    nii = obs.component("c0").ions["NII"]
    assert isinstance(nii, SampleObs)
    assert nii.median == pytest.approx(13.0, abs=0.006)           # the +0.023 dex tilt is gone
    assert isinstance(obs.component("c0").ions["CII"], UpperLimit)   # the other flat-N column stays a limit
    assert "promoted" in obs.source and "ESS" in obs.source
    with pytest.raises(ValueError):
        from_tahr_mcmc(mcmc, layout_json=layout, promote=("c0/CIII",))     # not sampled flat in N
    with pytest.raises(ValueError):
        from_tahr_mcmc(mcmc, layout_json=layout, promote=("c0/OVI",))      # matches nothing


def test_from_table_and_roundtrip(tmp_path):
    csv = tmp_path / "obs.csv"
    csv.write_text(
        "system,component,ion,kind,logN,err_lo,err_hi,z\n"
        "S,c0,HI,det,15.0,0.1,0.2,0.3\nS,c0,CIV,upper,13.5,0.1,,0.3\nS,c0,OVI,lower,14.0,0.1,,0.3\nS,c1,HI,det,14.0,0.1,0.1,0.3\nS,c1,NV,predicted,,,,0.3\n"
    )
    obs = from_table(csv)
    assert obs.name == "S" and obs.z == 0.3 and obs.labels == ("c0", "c1")
    c0 = obs.component("c0")
    assert isinstance(c0.ions["HI"], Detection) and c0.ions["HI"].sig_hi == 0.2
    assert isinstance(c0.ions["CIV"], UpperLimit) and isinstance(c0.ions["OVI"], LowerLimit)
    assert isinstance(obs.component("c1").ions["NV"], Predicted)
    d = obs.to_dict()
    assert d["components"][0]["ions"]["CIV"]["kind"] == "upper"


def test_from_table_range(tmp_path):
    csv = tmp_path / "obs.csv"
    csv.write_text(
        "system,component,ion,kind,logN,err_lo,err_hi,z,lo,hi\n"
        "S,c0,HI,range,,,,0.3,15.0,18.0\nS,c0,CIV,upper,13.5,0.1,,0.3,,\nS,c1,HI,range,,0.1,,0.3,14.5,17.0\n"
    )
    obs = from_table(csv)
    assert obs.component("c0").ions["HI"] == Range(15.0, 18.0)  # default softness 0.05
    assert obs.component("c1").ions["HI"] == Range(14.5, 17.0, sigma_dex=0.1)  # err_lo is the softness
    assert isinstance(obs.component("c0").ions["CIV"], UpperLimit)
    assert obs.to_dict()["components"][1]["ions"]["HI"]["value"] == pytest.approx(15.75)
    no_cols = tmp_path / "bad.csv"
    no_cols.write_text("system,component,ion,kind,logN,err_lo,err_hi,z\nS,c0,HI,range,16.0,,,0.3\n")
    with pytest.raises(ValueError, match="'lo' and 'hi'"):
        from_table(no_cols)


def test_merge_table_adds_but_never_overwrites(tmp_path):
    mcmc, layout = _write_tahr_dir(tmp_path)
    obs = from_tahr_mcmc(mcmc, layout_json=layout, joint="system")
    fitted_siiii = obs.component("cool").ions["SiIII"]
    joint_keys = list(obs.joint.keys)
    csv = tmp_path / "extra.csv"
    csv.write_text(
        "system,z,component,ion,kind,logN,err_lo,err_hi,transition,flag\n"
        "TEST,0.25,cool,SiIV,upper,12.3,0.1,,SiIV_1,\n"        # new ion -> added
        "TEST,0.25,cool,SiIII,upper,11.0,0.1,,SiIII,\n"        # fitted -> must not be overwritten
        "TEST,0.25,cool,CII,det,13.2,0.15,0.15,CII_1,\n"       # new detection -> added
        "TEST,0.25,nowhere,CIV,upper,13.0,0.1,,CIV_1,\n"       # component not modelled -> skipped
    )
    notes = merge_table(obs, csv)
    cool = obs.component("cool")
    assert cool.ions["SiIII"] is fitted_siiii
    assert isinstance(cool.ions["SiIV"], UpperLimit) and cool.ions["SiIV"].logN == 12.3
    assert isinstance(cool.ions["CII"], Detection)
    assert "nowhere" not in obs.labels
    assert list(obs.joint.keys) == joint_keys and ("cool", "SiIV") not in obs.jointly_scored()
    assert any("kept fitted cool/SiIII" in n for n in notes) and any("skipped nowhere" in n for n in notes)
    assert "table:" in obs.source


def test_exclude_ions_drops_columns_joint_and_table_rows(tmp_path):
    pytest.importorskip("sklearn")
    mcmc, layout = _write_tahr_dir(tmp_path)
    obs = from_tahr_mcmc(mcmc, layout_json=layout, joint="system", joint_kwargs={"n_components": 3},
                         exclude_ions=("OVI", "SiII"))
    assert obs.labels == ("cool", "hi_only")  # the O VI-only component disappears entirely
    assert set(obs.ions()) == {"HI", "SiIII"}
    assert all(ion not in ("OVI", "SiII") for _, ion in obs.joint.keys)
    csv = tmp_path / "extra.csv"
    csv.write_text(
        "system,z,component,ion,kind,logN,err_lo,err_hi,transition,flag\n"
        "TEST,0.25,cool,SiII,upper,12.0,0.1,,SiII_1,\n"     # excluded -> skipped
        "TEST,0.25,cool,CII,upper,13.2,0.1,,CII_1,\n"       # not excluded -> added
    )
    notes = merge_table(obs, csv, exclude_ions=("OVI", "SiII"))
    assert "SiII" not in obs.component("cool").ions and "CII" in obs.component("cool").ions
    assert any("excluded cool/SiII" in n for n in notes)
    # ceiling: kept, but only as an upper limit at the 95th percentile, and outside the joint term
    ceil = from_tahr_mcmc(mcmc, layout_json=layout, joint="system", joint_kwargs={"n_components": 3},
                          ceiling_ions=("OVI",))
    ovi = ceil.component("warm").ions["OVI"]
    assert isinstance(ovi, UpperLimit) and 14.4 < ovi.logN < 14.6
    assert all(ion != "OVI" for _, ion in ceil.joint.keys)
    # per-component entries ("<label>/<ion>") touch only that component
    per = from_tahr_mcmc(mcmc, layout_json=layout, ceiling_ions=("cool/SiIII",), exclude_ions=("warm/OVI",))
    assert isinstance(per.component("cool").ions["SiIII"], UpperLimit) and "warm" not in per.labels
    assert isinstance(per.component("cool").ions["HI"], SampleObs)
    # default: nothing excluded, identical to the old behaviour
    full = from_tahr_mcmc(mcmc, layout_json=layout)
    assert set(full.ions()) == {"HI", "SiII", "SiIII", "OVI"}


def test_from_tahr_mcmc_ranges_bypass_joint(tmp_path):
    pytest.importorskip("sklearn")
    from tahr.cloudy.likelihood import LikelihoodTerms

    mcmc, layout = _write_tahr_dir(tmp_path)
    kw = dict(layout_json=layout, joint_kwargs={"n_components": 3})
    obs = from_tahr_mcmc(mcmc, joint="system", ranges={"cool/HI": (15.5, 18.0)}, **kw)
    cool = obs.component("cool")
    assert cool.ions["HI"] == Range(15.5, 18.0)
    assert obs.joint.keys == (("cool", "SiII"), ("cool", "SiIII"), ("hi_only", "HI"), ("warm", "OVI"))
    assert ("cool", "HI") not in obs.jointly_scored()
    assert isinstance(obs.component("hi_only").ions["HI"], SampleObs)  # the per-component key touches only cool
    # the ranged column is scored by its own flat term: moving it inside the box changes nothing
    terms = LikelihoodTerms(obs, obs.keys())
    assert terms.n_terms == 2
    pred = np.array([[16.0, 10.2, 13.0, 14.0, 14.3], [17.5, 10.2, 13.0, 14.0, 14.3], [15.0, 10.2, 13.0, 14.0, 14.3]])
    lp = terms(pred)
    assert lp[0] == pytest.approx(lp[1]) and lp[2] < lp[0] - 50
    # component-level joint: the ranged ion leaves the component GMM, the others stay in it
    comp = from_tahr_mcmc(mcmc, joint="component", ranges={"cool/HI": (15.5, 18.0)}, **kw).component("cool")
    assert comp.joint.keys == ("SiII", "SiIII") and comp.marginal_ions() == ("HI",)
    # a bare ion applies to every component, the per-component key wins; a third element is the softness
    both = from_tahr_mcmc(mcmc, layout_json=layout, ranges={"HI": (14.0, 18.0, 0.1), "hi_only/HI": (13.0, 15.0)})
    assert both.component("cool").ions["HI"] == Range(14.0, 18.0, sigma_dex=0.1)
    assert both.component("hi_only").ions["HI"] == Range(13.0, 15.0)
    assert isinstance(both.component("cool").ions["SiIII"], SampleObs)
    # quantiles-only path too
    q = from_tahr_mcmc(mcmc, z=0.25, use_samples=False, labels={0: "c0"}, ranges={"c0/HI": (15.0, 17.0)})
    assert q.component("c0").ions["HI"] == Range(15.0, 17.0)
    # a key that matches nothing (typo, excluded, unselected) raises instead of silently using the posterior
    with pytest.raises(ValueError, match="match no selected column"):
        from_tahr_mcmc(mcmc, layout_json=layout, ranges={"cool/OVI": (13.0, 15.0)})
    with pytest.raises(ValueError, match="match no selected column"):
        from_tahr_mcmc(mcmc, layout_json=layout, exclude_ions=("HI",), ranges={"cool/HI": (15.0, 18.0)})
    with pytest.raises(ValueError, match="both a flat range and a ceiling"):
        from_tahr_mcmc(mcmc, layout_json=layout, ceiling_ions=("OVI",), ranges={"warm/OVI": (13.0, 15.0)})


def test_system_obs_helpers():
    obs = SystemObs("X", 0.1, [ComponentObs("a", {"HI": Detection(15, 0.1)}), ComponentObs("b", {"HI": UpperLimit(13.0)})])
    assert obs.keys() == [("a", "HI"), ("b", "HI")]
    with pytest.raises(KeyError):
        obs.component("c")


def test_system_level_joint_from_tahr(tmp_path):
    pytest.importorskip("sklearn")
    from tahr.cloudy.likelihood import LikelihoodTerms

    mcmc, layout = _write_tahr_dir(tmp_path)
    obs = from_tahr_mcmc(mcmc, layout_json=layout, joint="system", joint_kwargs={"n_components": 3})
    assert obs.joint is not None
    assert obs.joint.keys == (("cool", "HI"), ("cool", "SiII"), ("cool", "SiIII"), ("hi_only", "HI"), ("warm", "OVI"))
    assert obs.joint.clamp == {("cool", "SiII"): "upper"}
    assert obs.jointly_scored() == set(obs.joint.keys)
    assert all(c.joint is None for c in obs.components)
    terms = LikelihoodTerms(obs, obs.keys())
    assert terms.n_terms == 1 and not terms.marginal
    pred = np.array([[15.0, 10.2, 13.0, 14.0, 14.3], [15.0, 9.0, 13.0, 14.0, 14.3]])
    lp = terms(pred)
    assert np.isfinite(lp).all() and lp[0] == pytest.approx(lp[1])  # SiII clamped below its median
    assert "system joint GMM" in obs.describe() and obs.to_dict()["joint"]["keys"][1] == "cool/SiII"
    with pytest.raises(ValueError):
        from_tahr_mcmc(mcmc, layout_json=layout, joint="bogus")
    with pytest.raises(ValueError):
        SystemObs("X", 0.1, [ComponentObs("a", {"HI": Detection(15, 0.1)})], joint=obs.joint)
