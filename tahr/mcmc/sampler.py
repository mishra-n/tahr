"""Sampler drivers. emcee is the sampler; the registry/interface is kept minimal
so other ensemble or gradient-based samplers can be added later."""

from __future__ import annotations

import time
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

__all__ = ["SamplerOutput", "EmceeSampler", "SAMPLER_REGISTRY", "default_n_walkers"]


def default_n_walkers(n_params: int) -> int:
    """Default ensemble size: ``max(32, 2 * n_params + 2)``."""
    return max(32, 2 * n_params + 2)


def _make_batched_log_prob(logpost, n, *, n_processes=None, pool_inputs=None):
    """Build the vectorized ``(B, n) -> (B,)`` log-posterior emcee calls each step.

    With a single JAX device this is ``jax.jit(jax.vmap(logpost))``. With multiple
    devices — e.g. ``TAHR_CPU_DEVICES=N`` exposes N host CPU devices — the walker batch
    is sharded across devices with ``jax.pmap`` (``vmap`` within each shard) for
    data-parallel evaluation, which scales across cores better than XLA's single-device
    intra-op threadpool. The batch is padded to a multiple of the device count and
    unpadded on return, so any batch size works (emcee passes the full ensemble once,
    then half-ensembles each step).

    If ``n_processes`` (>1) is given together with ``pool_inputs`` (the picklable
    ``build_problem`` arguments), the batch is instead fanned out to a ``spawn``
    process pool of single-threaded JAX workers (see ``tahr.mcmc._pool``). This is
    the experimental per-core data-parallel backend; it is default-off. The caller
    owns the returned object's lifetime — if it has a ``.close()`` it must be
    closed when sampling finishes.
    """
    if n_processes and int(n_processes) > 1:
        if pool_inputs is None:
            raise ValueError("n_processes>1 requires pool_inputs (build_problem args)")
        from ._pool import PoolBatchedLogProb
        return PoolBatchedLogProb(pool_inputs, int(n_processes), n)

    n_dev = jax.local_device_count()
    if n_dev <= 1:
        vmapped = jax.jit(jax.vmap(logpost))
        return lambda y_batch: np.asarray(vmapped(jnp.asarray(y_batch)))

    pmapped = jax.pmap(lambda yb: jax.vmap(logpost)(yb))

    def log_prob(y_batch):
        y_batch = np.asarray(y_batch)
        B = y_batch.shape[0]
        per = -(-B // n_dev)  # ceil
        pad = n_dev * per - B
        if pad:
            y_batch = np.concatenate([y_batch, np.repeat(y_batch[-1:], pad, axis=0)], axis=0)
        out = np.asarray(pmapped(jnp.asarray(y_batch.reshape(n_dev, per, n))))
        return out.reshape(-1)[:B]

    return log_prob


def _resolve_moves(moves):
    """Map the ``moves`` argument to an emcee moves spec.

    The package samples on the *smooth, unconstrained* y-space (sigmoid box +
    ordered transforms, no hard boundaries), so differential-evolution moves mix
    these curved/correlated Voigt posteriors far better than the default stretch
    move — without the boundary-pinning that would otherwise trouble DE.

    ``"de"`` is 80% ``DEMove`` + 20% ``StretchMove``, both as emcee ships them. The stretch
    move is there for walkers far from the others, which ``DEMove`` alone can leave stuck: after
    10,000 steps on nine real problems 12 of 1440 walkers were stuck with ``DEMove`` alone and
    4 with this blend; intervals and autocorrelation times are the same.

    It used to be 80% ``DEMove`` + 20% ``DESnookerMove``, but the snooker move of every emcee
    release up to 3.1.6 does not leave the target distribution invariant (it divides by the
    square root of the distance and halves the exponent of the acceptance factor; corrected in emcee's
    repository in January 2025, not yet released). On a unit Gaussian the blend returned
    0.87 of the true variance in 12 dimensions and 0.73 in 48; the present one returns
    1.00. ``tests/test_moves.py`` reports when the installed emcee has a correct snooker;
    until the blend is restored here on purpose, upgrading emcee does not change ``"de"``.

    Accepts ``"de"`` (default), ``"de-snooker316"`` (the old blend, only for reproducing
    chains made with it), ``"stretch"`` / ``None`` (emcee's default StretchMove), or a raw
    emcee moves object/list which is passed through unchanged.
    """
    import emcee

    if moves == "de":
        return [(emcee.moves.DEMove(), 0.8), (emcee.moves.StretchMove(), 0.2)]
    if moves == "de-snooker316":
        return [(emcee.moves.DEMove(), 0.8), (emcee.moves.DESnookerMove(), 0.2)]
    if moves in (None, "stretch"):
        return None
    return moves


def moves_label(moves) -> str:
    """Name of the proposal that ``moves`` resolves to, e.g. ``"DEMove"`` or
    ``"0.8*DEMove+0.2*StretchMove"``. Stored with a chain so that a continuation can tell
    whether earlier samples came from the same sampler."""
    resolved = _resolve_moves(moves)
    if resolved is None:
        return "StretchMove"
    if not isinstance(resolved, (list, tuple)):
        return type(resolved).__name__
    pairs = [m if isinstance(m, tuple) else (m, 1.0) for m in resolved]
    total = float(sum(w for _, w in pairs))
    if len(pairs) == 1:
        return type(pairs[0][0]).__name__
    return "+".join(f"{w / total:g}*{type(m).__name__}" for m, w in pairs)


def _emcee_seed(seed) -> int:
    """32-bit seed for emcee's proposal generator, derived from ``mcmc_fit``'s ``seed``.

    Kept separate from the stream that draws the initial ensemble (a ``default_rng(seed)``
    Generator), so the two are independent.
    """
    return int(np.random.SeedSequence([int(seed), 0x7A4]).generate_state(1)[0])


@dataclass(frozen=True)
class SamplerOutput:
    """What a sampler driver returns to :func:`tahr.mcmc_fit` (y-space chain plus
    bookkeeping); converted there into an :class:`~tahr.mcmc.MCMCResult`."""

    chain_y: np.ndarray          # (n_walkers, n_post, n_params) post-burn, y-space
    accept_fraction: float
    n_eval: int
    log_prob: np.ndarray | None  # (n_walkers, n_post) if stored
    wall_s: float
    name: str
    # n_steps="auto" (windowed controller) extras — None on the fixed-steps path
    n_steps_run: int | None = None    # true sampler steps actually taken
    burn_used: int | None = None      # true-step burn actually discarded
    controller: dict | None = None    # per-window history + convergence verdict
    # the ensemble's final state in y-space (n_walkers, n_params): what init_y needs to
    # CONTINUE this chain in a later run (the stored chain may be thinned)
    final_y: np.ndarray | None = None


class EmceeSampler:
    """emcee ``EnsembleSampler`` driver (vectorized log-posterior)."""

    name = "emcee"

    def run(self, problem, *, n_walkers, n_steps, burn, seed, init_jitter=0.3,
            init_from_pipeline=True, moves="de", progress=False,
            store_log_prob=False, n_processes=None, pool_inputs=None,
            convergence=None, log_prob_backend=None, init_y=None,
            merged_check_fn=None, checkpoint_fn=None) -> SamplerOutput:
        """Run the ensemble on ``problem.log_posterior_from_y``.

        Arguments are those :func:`tahr.mcmc_fit` documents. ``pool_inputs`` are
        the picklable ``build_problem`` arguments for the experimental JAX worker
        pool; ``log_prob_backend`` is a pre-built batched log-posterior (e.g. the
        NumPy pool), which this method closes when it finishes;
        ``merged_check_fn`` judges the merged chain for ``convergence_prefix``.
        Raises ``RuntimeError`` if any initial walker has a non-finite
        log-posterior.
        """
        import emcee

        n = problem.n_params
        if log_prob_backend is not None:
            # pre-built backend (e.g. the fastlike fork pool); run() owns its
            # lifetime and closes it in the finally below
            log_prob = log_prob_backend
        else:
            log_prob = _make_batched_log_prob(
                problem.log_posterior_from_y, n,
                n_processes=n_processes, pool_inputs=pool_inputs)

        try:
            rng = np.random.default_rng(seed)
            if init_y is not None:
                # Warm start: continue from an existing ensemble state (e.g. the
                # last step of a previous chain). Burn-in is still applied (the
                # ``burn`` steps, or the controller's automatic burn).
                p0 = np.asarray(init_y, dtype=float)
                if p0.shape != (n_walkers, n):
                    raise ValueError(
                        f"init_y must be (n_walkers, n_params) = {(n_walkers, n)}, "
                        f"got {p0.shape}")
            elif init_from_pipeline:
                p0 = problem.y_init[None, :] + init_jitter * rng.standard_normal((n_walkers, n))
            else:
                # Gaussian ball around y = 0, the centre of every unordered box
                p0 = init_jitter * rng.standard_normal((n_walkers, n))
            # The box/ordering scheme alone gives a fully-smooth target, but a
            # derived (T, b_NT) prior is exactly zero outside its rectangle --
            # and the sampling box only ENCLOSES that rectangle, so a jittered
            # walker can legally land at -inf. Pull those back toward y_init,
            # which build_problem projects inside the support.
            lp0 = log_prob(p0)
            if getattr(problem, "derived_broadening", ()) and init_from_pipeline:
                for _ in range(20):                       # 2^-20 ~ 1e-6 x jitter
                    bad_mask = ~np.isfinite(lp0)
                    if not bad_mask.any():
                        break
                    p0[bad_mask] = (problem.y_init[None, :]
                                    + 0.5 * (p0[bad_mask] - problem.y_init[None, :]))
                    lp0 = log_prob(p0)
            if not np.all(np.isfinite(lp0)):
                bad = int(np.sum(~np.isfinite(lp0)))
                extra = ""
                if getattr(problem, "derived_broadening", ()):
                    fills = ", ".join(f"{t.fill_fraction:.2f}"
                                      for t in problem.derived_broadening)
                    extra = (f" A derived (T, b_NT) prior is active (box fill {fills});"
                             " it is -inf outside its rectangle. Check that the prior"
                             " bounds contain the least-squares solution.")
                raise RuntimeError(f"{bad}/{n_walkers} initial walkers have non-finite log-prob "
                                   f"(unexpected for the smooth box/ordering scheme).{extra}")

            sampler = emcee.EnsembleSampler(n_walkers, n, log_prob, vectorize=True,
                                            moves=_resolve_moves(moves))
            # emcee draws its proposals from a RandomState it copied from NumPy's global
            # state at construction; seed it from `seed` so a chain is reproducible.
            sampler.random_state = np.random.RandomState(_emcee_seed(seed)).get_state()
            t0 = time.perf_counter()
            if n_steps == "auto":
                from .controller import ConvergenceConfig, run_windowed
                from .diagnostics import compute_diagnostics, gate_diagnostics
                cfg = convergence or ConvergenceConfig()

                def _diag(samples_named):
                    return compute_diagnostics(
                        samples_named,
                        accept_prob=float(np.mean(sampler.acceptance_fraction)),
                        num_warmup=0, prior_spec=problem.prior_spec,
                        ordering_notes=problem.ordering_notes)

                chain_post, burn_stored, report = run_windowed(
                    sampler, p0, cfg, param_names=problem.param_names,
                    compute_diagnostics_fn=_diag if cfg.check_spacing is None else gate_diagnostics,
                    progress=progress,
                    merged_check_fn=merged_check_fn, checkpoint_fn=checkpoint_fn)
                wall = time.perf_counter() - t0
                thin = report["thin"]
                chain_y = np.transpose(chain_post, (1, 0, 2))       # (nw, n_post, n)
                lp = None
                if store_log_prob:
                    lp = np.transpose(sampler.get_log_prob(discard=burn_stored), (1, 0))
                return SamplerOutput(
                    chain_y=chain_y,
                    accept_fraction=float(np.mean(sampler.acceptance_fraction)),
                    n_eval=int(n_walkers * report["true_steps"]), log_prob=lp,
                    wall_s=wall, name=self.name,
                    n_steps_run=int(report["true_steps"]),
                    burn_used=int(burn_stored * thin), controller=report,
                    final_y=np.asarray(sampler.get_last_sample().coords, dtype=float))

            sampler.run_mcmc(p0, n_steps, progress=progress)
            wall = time.perf_counter() - t0
        finally:
            # the process pool (if any) owns OS resources; always tear it down
            if hasattr(log_prob, "close"):
                log_prob.close()

        chain_y = np.transpose(sampler.get_chain(), (1, 0, 2))[:, burn:, :]  # (nw, n_post, n)
        lp = None
        if store_log_prob:
            lp = np.transpose(sampler.get_log_prob(), (1, 0))[:, burn:]
        return SamplerOutput(
            chain_y=chain_y, accept_fraction=float(np.mean(sampler.acceptance_fraction)),
            n_eval=int(n_walkers * n_steps), log_prob=lp, wall_s=wall, name=self.name,
            n_steps_run=int(n_steps), burn_used=int(burn),
            final_y=np.asarray(sampler.get_last_sample().coords, dtype=float))


SAMPLER_REGISTRY = {"emcee": EmceeSampler}
