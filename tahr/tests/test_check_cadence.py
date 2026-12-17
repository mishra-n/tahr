"""Looking at convergence less often (ConvergenceConfig.check_spacing) must not change the rule.

A recorded chain is replayed through the controller with a clock the test controls, so "a check costs more
sampling time than it is worth" is exact and the tests are fast."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("emcee")
pytest.importorskip("arviz")

from tahr.mcmc import controller
from tahr.mcmc.controller import ConvergenceConfig, run_windowed
from tahr.mcmc.diagnostics import compute_diagnostics, gate_diagnostics


def _chain(rng, n_step=6000, n_walk=24, n_par=3, rho=0.9, drift=3.0):
    """AR(1) walkers that start ``drift`` away from where they settle."""
    x = np.empty((n_step, n_walk, n_par))
    x[0] = drift * rng.standard_normal((n_walk, n_par)) + drift
    for i in range(1, n_step):
        x[i] = rho * x[i - 1] + np.sqrt(1 - rho ** 2) * rng.standard_normal((n_walk, n_par))
    return x


class _Replay:
    """The parts of emcee.EnsembleSampler the controller uses, reading from a recorded chain."""

    def __init__(self, chain, clock, step_cost):
        self.x, self.n, self.clock, self.step_cost = chain, 0, clock, step_cost
        self.acceptance_fraction = np.full(chain.shape[1], 0.3)

    def run_mcmc(self, state, n, thin_by=1, progress=False):
        self.n += n
        self.clock[0] += n * self.step_cost
        return state

    def get_chain(self, discard=0):
        return self.x[discard:self.n]

    def get_autocorr_time(self, quiet=True):
        import emcee
        self.clock[0] += self.n * 4e-3                     # checks get dearer as the chain grows
        return emcee.autocorr.integrated_time(self.x[:self.n], quiet=True)

    def get_last_sample(self):
        return type("S", (), {"coords": self.x[self.n - 1]})()


def _full(named):
    return compute_diagnostics(named, accept_prob=0.3, num_warmup=0, prior_spec={})


def _run(monkeypatch, chain, *, diag=None, checkpoints=None, step_cost=1e-3, **cfg):
    clock = [0.0]
    monkeypatch.setattr(controller.time, "perf_counter", lambda: clock[0])
    names = [f"p{i}" for i in range(chain.shape[2])]
    # as EmceeSampler does it: today's full summary after every window, the short version for spaced checks
    diag = diag or (gate_diagnostics if cfg.get("check_spacing") else _full)
    s = _Replay(chain, clock, step_cost)
    c = ConvergenceConfig(**{**dict(window=200, max_steps=len(chain), thin_by=1, rhat_target=1.02, ess_target=400,
                                    tau_factor=20.0), **cfg})
    fn = None if checkpoints is None else lambda ch, y, e: checkpoints.append((ch.copy(), y, e, clock[0]))
    return run_windowed(s, chain[0], c, param_names=names, compute_diagnostics_fn=diag, checkpoint_fn=fn)


def test_gate_diagnostics_are_the_same_numbers():
    rng = np.random.default_rng(0)
    for kw in (dict(), dict(n_step=40), dict(drift=0.0, rho=0.99), dict(n_step=801, n_walk=7)):
        x = _chain(rng, **{**dict(n_step=1500), **kw})
        named = {f"p{i}": x[:, :, i].T for i in range(3)}
        full = compute_diagnostics(named, accept_prob=0.3, num_warmup=0, prior_spec={})
        gate = gate_diagnostics(named)
        for k, v in gate.items():
            assert full[k] == v, k


def test_gate_diagnostics_with_an_odd_number_of_draws():
    """ArviZ drops the middle draw of an odd chain, and az.summary and az.rhat do it at different points. Short
    chains make that visible after rounding to two decimals: many of them must all agree with az.summary."""
    rng = np.random.default_rng(1)
    differs = 0
    import arviz as az
    for _ in range(150):
        x = np.cumsum(rng.standard_normal((4, int(rng.choice([9, 11, 15, 21])))), axis=1) ** 2
        full = _full({"p": x})
        assert gate_diagnostics({"p": x})["r_hat"] == full["r_hat"]
        assert gate_diagnostics({"p": x})["ess_bulk"] == full["ess_bulk"]
        differs += round(float(az.rhat(x)), 2) != full["r_hat"]["p"]
    assert differs > 0                                  # the case exists: the plain az.rhat would have failed


@pytest.mark.parametrize("seed", range(6))
def test_never_stops_earlier_and_by_the_same_rule(monkeypatch, seed):
    chain = _chain(np.random.default_rng(seed), rho=[0.8, 0.9, 0.95][seed % 3])
    post0, _, every = _run(monkeypatch, chain)
    post1, burn, spaced = _run(monkeypatch, chain, check_spacing=20.0)
    assert every["n_checks"] == every["n_windows"]
    assert spaced["n_checks"] < spaced["n_windows"]
    assert spaced["true_steps"] >= every["true_steps"]
    last = spaced["history"][-1]
    if spaced["converged"]:
        assert last["gate_rhat"] <= 1.02 and last["min_ess_bulk"] >= 400
        assert last["stored_steps"] > 20.0 * last["tau_max_stored"]
    # a check at a given length sees exactly what the every-window run saw there
    seen = {h["stored_steps"]: h for h in every["history"]}
    for h in spaced["history"]:
        if h["stored_steps"] in seen:
            same = seen[h["stored_steps"]]
            assert all(h[k] == same[k] for k in ("tau_max_stored", "burn_stored", "max_rhat", "min_ess_bulk"))
    assert np.array_equal(post1, chain[burn:spaced["stored_steps"]])


def test_spacing_zero_checks_every_window_with_the_short_diagnostics(monkeypatch):
    """check_spacing=0: the same stopping point and checks as None, only cheaper to compute."""
    for seed in range(3):
        chain = _chain(np.random.default_rng(seed), rho=[0.8, 0.9, 0.95][seed])
        _, _, every = _run(monkeypatch, chain)
        _, _, zero = _run(monkeypatch, chain, check_spacing=0.0)
        assert zero["n_checks"] == zero["n_windows"] == every["n_checks"]
        assert (zero["true_steps"], zero["stop_reason"]) == (every["true_steps"], every["stop_reason"])
        for a, b in zip(every["history"], zero["history"]):
            assert all(a[k] == b[k] for k in ("stored_steps", "tau_max_stored", "burn_stored", "max_rhat", "min_ess_bulk"))


def test_checking_stays_below_its_share(monkeypatch):
    chain = _chain(np.random.default_rng(3), rho=0.98)
    _, _, r = _run(monkeypatch, chain, check_spacing=20.0, ess_target=1e9)
    sampling = r["true_steps"] * 1e-3
    checks = sum(h["stored_steps"] * 4e-3 for h in r["history"][1:-1])       # all but the first and the last one
    assert checks <= sampling / 20.0 * 1.5 + 4e-3 * 400


def test_budget_ends_with_a_check(monkeypatch):
    chain = _chain(np.random.default_rng(4))
    _, _, r = _run(monkeypatch, chain, check_spacing=1e9, ess_target=1e9)
    assert r["stop_reason"] == "max_steps" and r["history"][-1]["stored_steps"] == len(chain) == r["stored_steps"]
    _, _, r = _run(monkeypatch, chain, check_spacing=1e9, ess_target=1e9, max_wall_s=3.0)
    assert r["stop_reason"] == "wall_budget" and r["history"][-1]["stored_steps"] == r["stored_steps"] < len(chain)


def test_checkpoints_go_on_between_checks(monkeypatch):
    chain, saved = _chain(np.random.default_rng(5)), []
    _run(monkeypatch, chain, check_spacing=1e9, ess_target=1e9, checkpoints=saved, checkpoint_every_s=1.0)
    times = [t for *_, t in saved]
    assert len(saved) >= 3 and np.all(np.diff(times[:-1]) >= 1.0)
    for ch, y, e, _ in saved:
        assert np.array_equal(y, chain[e["stored_steps"] - 1])
        assert np.array_equal(ch, chain[e["burn_stored"]:e["stored_steps"]])
    every = []
    _run(monkeypatch, chain, ess_target=1e9, checkpoints=every)
    assert len(every) == len(chain) // 200                                  # default: after every window


def test_rhat_restricted_to_named_parameters_is_unchanged(monkeypatch):
    chain = _chain(np.random.default_rng(6))
    only = lambda s: {k: v for k, v in _full(s).items() if k in ("max_rhat", "min_ess_bulk")}  # noqa: E731
    _, _, a = _run(monkeypatch, chain, diag=_full, rhat_params=("p1",))
    _, _, b = _run(monkeypatch, chain, diag=only, rhat_params=("p1",))      # no per-name values: the long way
    assert [(h["gate_rhat"], h["excluded_max_rhat"]) for h in a["history"]] == [
        (h["gate_rhat"], h["excluded_max_rhat"]) for h in b["history"]]
