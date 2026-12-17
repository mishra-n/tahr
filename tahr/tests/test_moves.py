"""The emcee moves tahr samples with leave a known target unchanged.

The target is a unit Gaussian: no data, no prior, true variance exactly 1 in every dimension. A
correct sampler returns that variance whatever the walkers do, so this catches a move whose
acceptance rule is wrong even though its chains look converged.
"""

from __future__ import annotations

import numpy as np
import pytest

emcee = pytest.importorskip("emcee")

from tahr.mcmc.sampler import _resolve_moves, moves_label  # noqa: E402


def _gaussian_variance(moves, *, ndim=12, n_walkers=64, n_steps=8000, burn=800, seed=5):
    """Mean over dimensions of the sampled variance of a unit Gaussian."""
    sampler = emcee.EnsembleSampler(n_walkers, ndim, lambda y: -0.5 * np.sum(y * y, axis=1),
                                    vectorize=True, moves=moves)
    sampler.random_state = np.random.RandomState(seed).get_state()
    p0 = np.random.default_rng(seed).standard_normal((n_walkers, ndim))
    sampler.run_mcmc(p0, n_steps)
    return float(sampler.get_chain(discard=burn).var(axis=(0, 1)).mean())


def test_default_moves_return_the_true_variance():
    # Monte-Carlo error ~0.5%; the old DE + snooker blend returns ~0.87 here
    assert _gaussian_variance(_resolve_moves("de")) == pytest.approx(1.0, abs=0.03)


def test_mcmc_fit_and_fit_cloudy_default_to_de():
    import inspect

    from tahr import mcmc_fit
    from tahr.cloudy.inference import fit_cloudy

    assert inspect.signature(mcmc_fit).parameters["moves"].default == "de"
    assert inspect.signature(fit_cloudy).parameters["moves"].default == "de"


@pytest.mark.xfail(strict=False, reason="emcee <= 3.1.6 releases a biased DESnookerMove "
                                        "(corrected in emcee's repository in January 2025)")
def test_installed_emcee_has_a_correct_snooker_move():
    """XPASS here means the installed emcee is fixed: the DE + snooker blend can then be restored
    as ``moves="de"`` in ``tahr.mcmc.sampler._resolve_moves``, on purpose and with a new label."""
    assert _gaussian_variance(emcee.moves.DESnookerMove(), n_steps=4000,
                              burn=400) == pytest.approx(1.0, abs=0.05)


def test_moves_label_names_what_was_sampled_with():
    assert moves_label("de") == "0.8*DEMove+0.2*StretchMove"
    assert moves_label("de-snooker316") == "0.8*DEMove+0.2*DESnookerMove"
    assert moves_label("stretch") == moves_label(None) == "StretchMove"
    assert moves_label(emcee.moves.StretchMove()) == "StretchMove"
    assert moves_label([(emcee.moves.DEMove(), 3), (emcee.moves.StretchMove(), 1)]) == \
        "0.75*DEMove+0.25*StretchMove"
