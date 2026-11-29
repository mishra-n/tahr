"""CloudModel: parameter layout, phase summing, offsets, ties, priors, derived quantities, abundance patterns."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pytest

from tahr.cloudy.derived import LOG_KPC_CM
from tahr.cloudy.interp import GridInterpolator
from tahr.cloudy.model import CloudModel, Phase, parse_inequality
from tahr.cloudy.observations import ComponentObs, Detection, Predicted, SystemObs, UpperLimit
from tahr.cloudy.patterns import AbundancePattern, BoundPattern
from tahr.cloudy.species import element_of
from tahr.tests.test_cloudy_grid import synthetic_grid


def _interp():
    return GridInterpolator(synthetic_grid(), fixed={"z": 0.1})


def _obs():
    return SystemObs("S", 0.1, [ComponentObs("c0", {"HI": Detection(15.0, 0.1), "CIV": Detection(13.0, 0.1), "OVI": UpperLimit(13.5)})])


def test_single_phase_layout_and_prediction():
    interp = _interp()
    model = CloudModel(interp, [Phase("c0")], obs=_obs())
    assert model.param_names == ("c0_logZ", "c0_lognH", "c0_logNHI")
    assert model.bounds.tolist() == [[-2.0, 0.0], [-4.0, -1.0], [14.0, 16.0]]
    assert model.keys == [("c0", "HI"), ("c0", "CIV"), ("c0", "OVI")]
    theta = np.array([[-1.0, -2.5, 15.0], [0.0, -3.0, 14.5]])
    pred = model.predict(theta)
    ref = interp(theta)
    np.testing.assert_allclose(pred[:, 0], ref[:, interp.index_of("HI")])
    np.testing.assert_allclose(pred[:, 1], ref[:, interp.index_of("CIV")])
    assert np.isnan(model.predict(np.array([[-1.0, -5.0, 15.0]]))).all()
    lp = model.log_prior(np.array([[-1.0, -2.5, 15.0], [-3.0, -2.5, 15.0]]))
    assert lp[0] == 0.0 and lp[1] == -np.inf
    assert model.prior_spec()["c0_lognH"] == "Uniform(-4, -1)"
    d = model.to_dict()
    assert d["param_names"] == list(model.param_names) and d["mapping"] == {"c0": ["c0"]}


def test_offsets_bounds_fixed_and_predict_ions():
    interp = _interp()
    phase = Phase("c0", free=("logZ", "lognH"), fixed={"logNHI": 15.0}, bounds={"lognH": (-3.5, -1.5)},
                  offsets={"C": (-1.0, 1.0)}, fixed_offsets={"O": 0.5}, reference="Si")
    model = CloudModel(interp, [phase], obs=_obs(), predict_ions=("OVI", "CIV"))
    assert model.param_names == ("c0_logZ", "c0_lognH", "c0_[C/Si]")
    assert model.bounds[1].tolist() == [-3.5, -1.5]
    theta = np.array([[-1.0, -2.5, 0.4]])
    pred = model.predict_dict(theta)
    base = interp(np.array([[-1.0, -2.5, 15.0]]))[0]
    assert pred[("c0", "HI")][0] == pytest.approx(base[interp.index_of("HI")])
    assert pred[("c0", "CIV")][0] == pytest.approx(base[interp.index_of("CIV")] + 0.4)
    assert pred[("c0", "OVI")][0] == pytest.approx(base[interp.index_of("OVI")] + 0.5)
    with pytest.raises(ValueError):
        Phase("bad", offsets={"Si": (-1, 1)}, reference="Si")
    with pytest.raises(ValueError):
        CloudModel(interp, [Phase("c0", free=("logZ",))], obs=_obs())  # lognH/logNHI neither free nor fixed


def test_two_phases_summed_ties_and_inequalities():
    interp = _interp()
    obs = SystemObs("S", 0.1, [ComponentObs("comp", {"HI": Detection(15.3, 0.1), "OVI": Detection(13.0, 0.1)})])
    model = CloudModel(interp, [Phase("a"), Phase("b")], obs=obs, mapping={"comp": ["a", "b"]},
                       ties={"b_logZ": "a_logZ"}, inequalities=("a_lognH > b_lognH",))
    assert model.param_names == ("a_logZ", "a_lognH", "a_logNHI", "b_lognH", "b_logNHI")
    theta = np.array([[-1.0, -2.0, 15.0, -3.0, 15.0]])
    full = model.expand(theta)
    assert full.shape == (1, 6) and full[0, 3] == -1.0  # b_logZ copied from a_logZ
    pred = model.predict(theta)
    single = interp(np.array([[-1.0, -2.0, 15.0]]))[0][interp.index_of("HI")]
    assert pred[0, 0] == pytest.approx(single + np.log10(2))  # both phases have log N(HI) = 15
    assert model.log_prior(theta)[0] == 0.0
    assert model.log_prior(np.array([[-1.0, -3.5, 15.0, -3.0, 15.0]]))[0] == -np.inf  # a_lognH < b_lognH
    with pytest.raises(ValueError):
        CloudModel(interp, [Phase("a")], obs=obs, mapping={"comp": ["zzz"]})
    with pytest.raises(ValueError):
        CloudModel(interp, [Phase("a"), Phase("b")], obs=obs, mapping={"comp": ["a"]}, inequalities=("a_lognH > q",))
    assert parse_inequality("x <= y") == ("x", "<=", "y")


def test_length_priors_and_derived():
    interp = _interp()
    # logNH_total = logNHI + 3 - 0.5 lognH  ->  log L(kpc) = logNHI + 3 - 1.5 lognH - log(kpc)
    obs = _obs()
    theta = np.array([[-1.0, -3.0, 15.0]])
    logL = 15.0 + 3.0 + 4.5 - LOG_KPC_CM
    model = CloudModel(interp, [Phase("c0")], obs=obs, max_length_kpc=10 ** (logL + 0.1))
    assert model.log_prior(theta)[0] == 0.0
    tight = CloudModel(interp, [Phase("c0")], obs=obs, max_length_kpc=10 ** (logL - 0.1))
    assert tight.log_prior(theta)[0] == -np.inf
    total = CloudModel(interp, [Phase("c0")], obs=obs, total_max_length_kpc=10 ** (logL - 0.1))
    assert total.log_prior(theta)[0] == -np.inf
    d = model.derived(theta)
    assert d["c0_logL_kpc"][0] == pytest.approx(logL)
    assert d["c0_[Si/H]"][0] == -1.0
    assert d["c0_logT"][0] == pytest.approx(4.0 - 0.3)
    assert d["c0_logP_k"][0] == pytest.approx(-3.0 + 3.7)
    assert d["c0_logNH"][0] == pytest.approx(19.5)
    assert d["c0_logM_msun"][0] == pytest.approx(3 * 19.5 + 6.0 + np.log10(1.67262192e-24 / 1.98840987e33), abs=1e-3)
    two = CloudModel(interp, [Phase("a"), Phase("b", offsets={"C": (-1, 1)})],
                     obs=SystemObs("S", 0.1, [ComponentObs("a", {"HI": Detection(15, 0.1)}), ComponentObs("b", {"CIV": Detection(13, 0.1)})]),
                     jeans=True)
    th2 = np.array([[-1.0, -3.0, 15.0, -1.0, -2.0, 15.0, 0.3]])
    d2 = two.derived(th2)
    assert d2["b_[C/H]"][0] == pytest.approx(-0.7)
    assert "total_logL_kpc" in d2 and d2["total_logL_kpc"][0] > d2["a_logL_kpc"][0]
    assert np.isfinite(two.log_prior(th2)).all() or two.log_prior(th2)[0] == -np.inf  # Jeans prior evaluates


def test_predicted_only_keys_and_missing_species():
    interp = _interp()
    obs = SystemObs("S", 0.1, [ComponentObs("c0", {"HI": Detection(15, 0.1), "CIV": Predicted()})])
    model = CloudModel(interp, [Phase("c0")], obs=obs)
    assert ("c0", "CIV") in model.keys
    with pytest.raises(KeyError):
        CloudModel(interp, [Phase("c0")], obs=SystemObs("S", 0.1, [ComponentObs("c0", {"SiII": Detection(12, 0.1)})]))


# ---------------------------------------------------------------------------- abundance-pattern hook
@dataclass(frozen=True)
class SharedShift:
    """Toy abundance pattern: one sampled dex shift ``{label}_shift`` shared by ``elements``, Gaussian prior."""

    elements: tuple[str, ...] = ("C", "O")
    bounds: tuple[float, float] = (-1.0, 1.0)
    mu: float = 0.0
    sigma: float = 0.5
    reference: str | None = None
    report: bool = True

    def validate(self, phase):
        clash = [el for el in self.elements if el in phase.offsets or el in phase.fixed_offsets]
        if clash:
            raise ValueError(f"phase {phase.label}: {clash} carry both an offset and the shared shift")

    def offset_name(self, label, element):
        return None

    def spec_entries(self):
        return {"shared_shift": {"elements": list(self.elements), "bounds": list(self.bounds)}}

    def bind(self, phase, interp, *, offset_index, first_index):
        return _BoundSharedShift(self, phase.label, interp, first_index)


class _BoundSharedShift:
    param_names = ("shift",)

    def __init__(self, pattern, label, interp, first_index):
        self.pattern, self.label, self.j = pattern, label, first_index
        self.param_bounds = (pattern.bounds,)
        self.mask = np.array([1.0 if element_of(ion) in pattern.elements else 0.0 for ion in interp.species])

    def apply(self, vals, full):
        return vals + full[:, self.j][:, None] * self.mask[None, :]

    def log_prior_terms(self, full):
        yield -0.5 * ((full[:, self.j] - self.pattern.mu) / self.pattern.sigma) ** 2

    def derived(self, full, logZ):
        if not self.pattern.report:
            return None
        return {f"{self.label}_[M/H]": logZ, f"{self.label}_[shared/H]": logZ + full[:, self.j]}

    def prior_notes(self):
        return {f"{self.label}_shift": f" x Normal({self.pattern.mu:g}, {self.pattern.sigma:g})"}


def test_abundance_pattern_hook():
    interp = _interp()
    pattern = SharedShift(elements=("C",))
    assert isinstance(pattern, AbundancePattern)
    phase = Phase("c0", offsets={"N": (-1.0, 1.0)}, fixed_offsets={"O": 0.5}, abundance_pattern=pattern)
    model = CloudModel(interp, [phase], obs=_obs())
    assert isinstance(model._patterns[0], BoundPattern)
    # pattern parameters come after the axes and the offsets; the default offset names are kept
    assert model.param_names == ("c0_logZ", "c0_lognH", "c0_logNHI", "c0_[N/Si]", "c0_shift")
    assert model.bounds[-1].tolist() == [-1.0, 1.0]
    theta = np.array([[-1.0, -2.5, 15.0, 0.2, 0.3], [-0.5, -3.0, 14.5, -0.1, -0.4]])
    pred = model.predict_dict(theta)
    base = interp(theta[:, :3])
    np.testing.assert_allclose(pred[("c0", "HI")], base[:, interp.index_of("HI")])
    np.testing.assert_allclose(pred[("c0", "CIV")], base[:, interp.index_of("CIV")] + theta[:, 4])
    np.testing.assert_allclose(pred[("c0", "OVI")], base[:, interp.index_of("OVI")] + 0.5)   # fixed offset only
    # the prior term is added to the box prior; outside the pattern's box the prior is -inf
    np.testing.assert_allclose(model.log_prior(theta), -0.5 * (theta[:, 4] / 0.5) ** 2)
    assert model.log_prior(np.array([[-1.0, -2.5, 15.0, 0.2, 1.5]]))[0] == -np.inf
    assert model.prior_spec()["c0_shift"] == "Uniform(-1, 1) x Normal(0, 0.5)"
    # the pattern's derived entries replace the default [X/H] ones, in place
    d = model.derived(theta)
    keys = list(d)
    assert keys[:2] == ["c0_[M/H]", "c0_[shared/H]"] and "c0_[Si/H]" not in d and "c0_[N/H]" not in d
    np.testing.assert_allclose(d["c0_[shared/H]"], theta[:, 0] + theta[:, 4])
    assert keys[2:] == list(CloudModel(interp, [Phase("c0")], obs=_obs()).derived(theta[:, :3]))[1:]
    # returning None keeps the default entries
    quiet = CloudModel(interp, [Phase("c0", offsets={"N": (-1.0, 1.0)},
                                      abundance_pattern=SharedShift(elements=("C",), report=False))], obs=_obs())
    assert list(quiet.derived(theta))[:2] == ["c0_[Si/H]", "c0_[N/H]"]
    # the pattern's entries are saved with the phase; a phase without a pattern saves none
    spec = model.to_dict()["phases"][0]
    assert list(spec)[-1] == "shared_shift" and spec["shared_shift"]["elements"] == ["C"]
    assert set(Phase("c0").to_dict()) == set(spec) - {"shared_shift"}


def test_abundance_pattern_reference_validation_ties():
    interp = _interp()
    # a pattern can replace the reference element; the reference then cannot carry an offset
    assert Phase("c0", abundance_pattern=SharedShift(reference="O")).reference == "O"
    assert Phase("c0", abundance_pattern=SharedShift()).reference == "Si"
    with pytest.raises(ValueError, match="reference element"):
        Phase("c0", fixed_offsets={"O": 0.1}, abundance_pattern=SharedShift(elements=("C",), reference="O"))
    with pytest.raises(ValueError, match="carry both"):
        Phase("c0", offsets={"C": (-1.0, 1.0)}, abundance_pattern=SharedShift())
    with pytest.raises(TypeError):
        Phase("c0", abundance_pattern=object())
    # pattern parameters take part in ties and inequalities like any other
    obs = SystemObs("S", 0.1, [ComponentObs("comp", {"HI": Detection(15.3, 0.1), "OVI": Detection(13.0, 0.1)})])
    model = CloudModel(interp, [Phase("a", abundance_pattern=SharedShift()), Phase("b", abundance_pattern=SharedShift())],
                       obs=obs, mapping={"comp": ["a", "b"]}, ties={"b_shift": "a_shift"},
                       inequalities=("a_lognH > b_lognH",))
    assert model.param_names == ("a_logZ", "a_lognH", "a_logNHI", "a_shift", "b_logZ", "b_lognH", "b_logNHI")
    full = model.expand(np.array([[-1.0, -2.0, 15.0, 0.3, -1.0, -3.0, 15.0]]))
    assert full[0, model.full_names.index("b_shift")] == 0.3
    # two prior terms (one per phase), both on the shared value
    lp = model.log_prior(np.array([[-1.0, -2.0, 15.0, 0.3, -1.0, -3.0, 15.0]]))[0]
    assert lp == pytest.approx(2 * -0.5 * (0.3 / 0.5) ** 2)
    assert "b_shift" not in model.prior_spec()
