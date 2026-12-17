# Configuration

Fitting spectra needs no configuration. A few inputs cannot ship with tahr (the Cloudy
executable, a directory for photoionization grids, instrument tables you download
yourself), and `tahr.config` resolves each of them in the same order:

1. the explicit function argument, when the caller passes one;
2. an environment variable;
3. the user config file: `$TAHR_CONFIG`, else `$XDG_CONFIG_HOME/tahr/config.ini`, else
   `~/.config/tahr/config.ini`;
4. a built-in default where one makes sense, otherwise an error that names every way to set
   the value.

## Settings

| Config file `[section] key` | Environment variable | Meaning | Used by |
|---|---|---|---|
| `[cloudy] exe` | `CLOUDY_EXE` (then `cloudy`) | the Cloudy executable | `run_grid`, `verify_environment` |
| `[cloudy] data` | `CLOUDY_DATA_PATH` | Cloudy's `data` directory | `run_grid`, `assemble_grid` (background table hash) |
| `[cloudy] grids` | `TAHR_CLOUDY_GRIDS` | root directory of the grid store | `grid_root`, `list_grids`, `resolve_grid` |
| `[cloudy] protect` | `TAHR_CLOUDY_PROTECT` | directories `run_grid` refuses to write under (`os.pathsep`-separated) | `run_grid` (override with `allow_protected=True`) |
| `[lsf] cos_nuv_table` | `TAHR_COS_NUV_LSF` | the STScI COS NUV model LSF table | `build_cos_nuv_lsf` |

Example `~/.config/tahr/config.ini`:

```ini
[cloudy]
exe = ~/cloudy/c23.01/source/cloudy.exe
data = ~/cloudy/c23.01/data
grids = /scratch/me/cloudy_grids
protect = /home

[lsf]
cos_nuv_table = ~/refdata/cos/nuv_model_lsf.dat
```

Paths may start with `~`. The file is parsed once per process; call
`tahr.config.reset_cache()` after editing it in a running session.

```python
from tahr.config import config_path, get_setting

print(config_path())
print(get_setting("cloudy", "grids"))      # None when set nowhere
```

`get_setting(section, key, explicit=None, default=None)` returns the resolved value or the
default; `require_setting(...)` raises `ConfigError` with instructions instead.

## Optical LSF tables

MIKE, HIRES and X-shooter LSFs read per-setup FWHM tables that you measure for your own
data. Pass `table=` to the builder, or put the file at
`tahr/data/lsf/<instrument>/<instrument>_lsf.csv` inside your installation to make it the
default for that instrument. The formats are in [models.md](models.md#gaussian-and-table-driven-lsfs).

## Environment variables read at run time

| Variable | Effect |
|---|---|
| `TAHR_CPU_DEVICES=N` | read at `import tahr`: ask XLA for `N` host CPU devices, so the JAX MCMC backend shards walkers over them with `pmap`. Must be set before tahr (or JAX) is first imported; it is ignored if `XLA_FLAGS` already sets a device count |
| `TAHR_FASTLIKE_VOIGT` | Voigt kernel of the NumPy likelihood used by the pool backend: `auto` (default: numba if installed and it passes a self-check against `scipy.special.wofz`, else wofz), `numba` (fail if unavailable), `wofz`. The threads backend uses its own, more accurate function (`table`) unless this is `numba`; with `wofz` it hands over to the pool |
| `TAHR_CONFIG` | path of the config file |
