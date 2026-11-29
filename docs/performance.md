# Performance

Most of the cost of a tahr analysis is in two places: compiling the model the first time
it is evaluated, and the number of log-posterior evaluations an MCMC run needs. This page
describes what the package already does about both and which settings you control.

## Compilation

JAX compiles a function the first time it sees a new structure (number of absorbers and
lines, LSF chunk layout, pixel selection). The first `least_squares_fit` of a model in a
fresh process therefore spends seconds to tens of seconds compiling; the iterations
themselves are cheap.

`least_squares_fit` caches its compiled program, keyed on the fit's structure, the data,
the frozen leaves and the convergence settings, with the initial parameters as an
argument. A second fit that differs only in its starting point (a refit, a restart from
another guess) reuses the compiled program. A changed window, LSF, line list or spectrum
compiles again.

`mcmc_fit` compiles its batched log-posterior once per run, at the first step.

For scripts run many times, JAX's persistent compilation cache
(`jax.config.update("jax_compilation_cache_dir", path)`) can avoid recompiling across
processes. It is not enabled by tahr.

## Evaluating only what the likelihood reads

The fitters never evaluate the model on the whole spectrum:

- The LSF is built per line group, so optical depth and continuum are computed only inside
  the LSF chunks.
- Within the chunks, `tahr.restricted` evaluates the optical depth only at the pixels within
  a kernel half-width of a likelihood pixel (inside a window, with finite positive σ), and
  convolves only the runs of pixels the likelihood reads. The result is identical to the
  full-grid model at those pixels; the test suite checks this.
- The LM Jacobian is formed directly by the chain rule through the optical depth, one
  absorber at a time.

The practical consequence: cost scales with the number of window pixels and lines, not with
the length of the spectrum. Narrow windows to the pixels that carry information.

## MCMC throughput

The cost of a chain is (steps) × (walkers) × (cost of one log-posterior). Each lever:

- **Dimension.** `marginalize_continuum=True` removes every continuum coefficient from the
  sampled space exactly. For multi-window fits it is usually the largest saving, and it also
  improves mixing.
- **Geometry.** `turb_frac` broadening and the default velocity ordering remove the curved
  `T`-`b_other` ridge and label switching, the two most common causes of long
  autocorrelation times ([models.md](models.md#broadening),
  [sampling.md](sampling.md#ordering-and-label-switching)).
- **Stopping.** `n_steps="auto"` stops when the chain is converged instead of after a guessed
  number of steps, and reports honestly when the budget ran out.
- **Parallel evaluation.** With `backend="jax"` the whole walker batch is one
  `jit(vmap(...))` call. On a CPU, XLA's intra-op threading does not spread that batch over
  many cores well. `backend="pool"` instead evaluates walker shards in a pool of
  single-threaded worker processes running a NumPy implementation of the same
  log-posterior (`tahr.fastlike`), one per core by default (`n_processes`). It pays off for
  large ensembles (`backend="auto"` selects it from 96 walkers), with at least about two
  walkers per worker per half-step.
- **Voigt kernel.** With the `fast` extra the pool workers use a numba implementation of
  the Voigt function, checked against `scipy.special.wofz` at start-up
  (`TAHR_FASTLIKE_VOIGT` overrides the choice; see [configuration.md](configuration.md)).
- **Devices.** `TAHR_CPU_DEVICES=N`, set before importing tahr, exposes `N` XLA host devices
  and the JAX backend shards walkers over them with `pmap`. The gain is modest compared to
  the pool.

## Threads and shared machines

Pool workers pin their BLAS and OpenMP pools to one thread (`threadpoolctl` from the `fast`
extra), so `n_processes` workers use that many cores. The parent process and the JAX
backend use XLA's own threads. On a shared machine, restrict a run to a set of cores from
outside (`taskset -c ...` on Linux, or a batch scheduler), set `n_processes` to the number of
cores you were given, and lower the process priority (`nice`) for long chains. Run long
chains in the background with a `checkpoint_fn` ([sampling.md](sampling.md#checkpoints-and-resuming)).

## macOS and process start methods

The pool backend tries the `fork` start method first, because the frozen model then
reaches the workers by copy-on-write. Forking a process that has started threads can hang
on some platforms, macOS among them; the pool runs a smoke evaluation with a timeout
(30 s) and rebuilds itself with `spawn` if fork fails or gives a different answer. With
`spawn` the model is pickled to each worker (a few MB) and your script must protect its
entry point:

```python
def main():
    ...  # build the model, then mcmc_fit(..., backend="pool")

if __name__ == "__main__":
    main()
```

`MCMCResult.diagnostics["backend"]` records which backend and start method a run used,
for example `"fastlike-pool(fork,8)"`.
