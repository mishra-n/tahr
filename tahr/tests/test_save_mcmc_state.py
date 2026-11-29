"""save_mcmc_result writes the chain state, and a saved chain can be continued from it."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("emcee")
pytest.importorskip("arviz")

from tahr import mcmc_fit, save_mcmc_result
from tahr.tests.test_mcmc_seed_and_clip import _problem


def test_state_file_round_trip_and_resume(tmp_path):
    init, spectrum, windows = _problem()
    kw = dict(n_walkers=12, n_steps=30, burn=5, seed=3, progress=False, ordering=None)
    first = mcmc_fit(init, spectrum, windows, **kw)
    save_mcmc_result(first, str(tmp_path), prefix="run")

    st = np.load(tmp_path / "run_mcmc_state.npz")
    assert list(st["free_param_names"]) == list(first.free_param_names)
    assert np.array_equal(st["samples_raw"], np.asarray(first.samples_raw))
    if first.final_y is not None:
        assert np.array_equal(st["final_y"], np.asarray(first.final_y))
    if first.log_prob is not None:
        assert np.array_equal(st["log_prob"], np.asarray(first.log_prob))
    assert (tmp_path / "run_mcmc_samples.npz").is_file() and (tmp_path / "run_mcmc.json").is_file()

    assert "final_y" in st.files, "mcmc_fit should return a final ensemble state"
    more = mcmc_fit(init, spectrum, windows, init_y=st["final_y"],
                    init_y_names=list(st["free_param_names"]), **kw)
    assert np.asarray(more.samples_raw).shape[-1] == len(first.free_param_names)
