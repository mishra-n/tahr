"""Site configuration: where tahr finds things that live outside the package.

A few inputs cannot ship with tahr: the Cloudy executable and its data directory, the
directory where photoionization grids are kept, and instrument tables that the user has
to download. Every such setting is resolved in the same order:

1. the explicit function argument, when the caller passes one;
2. an environment variable;
3. the user config file (``$TAHR_CONFIG``, else ``~/.config/tahr/config.ini``);
4. a built-in default where one makes sense, otherwise an error that says how to set it.

Settings
--------
=========================  ==============================  =====================================
``[section] key``          environment variable            meaning
=========================  ==============================  =====================================
``[cloudy] exe``           ``CLOUDY_EXE`` (or ``cloudy``)  the Cloudy executable
``[cloudy] data``          ``CLOUDY_DATA_PATH``            Cloudy's ``data`` directory
``[cloudy] grids``         ``TAHR_CLOUDY_GRIDS``           root directory that holds grids
``[cloudy] protect``       ``TAHR_CLOUDY_PROTECT``         directories ``run_grid`` refuses to
                                                           write under (``os.pathsep``-separated)
``[lsf] cos_nuv_table``    ``TAHR_COS_NUV_LSF``            STScI COS NUV model LSF table
=========================  ==============================  =====================================

Example ``~/.config/tahr/config.ini``::

    [cloudy]
    exe = ~/cloudy/c22.02/source/cloudy.exe
    data = ~/cloudy/c22.02/data
    grids = /scratch/me/cloudy_grids

    [lsf]
    cos_nuv_table = ~/refdata/cos/nuv_model_lsf.dat

This module imports only the standard library, so the NumPy-only Cloudy tools can use it.
"""

from __future__ import annotations

import configparser
import os
from pathlib import Path

__all__ = ["ConfigError", "config_path", "get_setting", "require_setting", "reset_cache", "SETTINGS"]

#: (section, key) -> environment variables consulted, in order.
SETTINGS: dict[tuple[str, str], tuple[str, ...]] = {
    ("cloudy", "exe"): ("CLOUDY_EXE", "cloudy"),
    ("cloudy", "data"): ("CLOUDY_DATA_PATH",),
    ("cloudy", "grids"): ("TAHR_CLOUDY_GRIDS",),
    ("cloudy", "protect"): ("TAHR_CLOUDY_PROTECT",),
    ("lsf", "cos_nuv_table"): ("TAHR_COS_NUV_LSF",),
}

_cache: dict[str, configparser.ConfigParser] = {}


class ConfigError(LookupError):
    """A required site setting is not set anywhere (argument, environment, config file)."""


def config_path() -> Path:
    """The config file tahr reads: ``$TAHR_CONFIG`` if set, else ``~/.config/tahr/config.ini``."""
    override = os.environ.get("TAHR_CONFIG")
    if override:
        return Path(override).expanduser()
    base = os.environ.get("XDG_CONFIG_HOME") or "~/.config"
    return Path(base).expanduser() / "tahr" / "config.ini"


def reset_cache() -> None:
    """Forget the parsed config file (it is re-read on the next lookup)."""
    _cache.clear()


def _parsed() -> configparser.ConfigParser:
    path = config_path()
    key = str(path)
    if key not in _cache:
        parser = configparser.ConfigParser(interpolation=None)
        if path.is_file():
            parser.read(path)
        _cache[key] = parser
    return _cache[key]


def get_setting(section: str, key: str, explicit: object = None, default: str | None = None) -> str | None:
    """Resolve one setting; ``None`` (or ``default``) when it is set nowhere.

    Parameters
    ----------
    section, key : str
        The config-file location, e.g. ``("cloudy", "exe")``. Must be a key of :data:`SETTINGS`.
    explicit : object, optional
        The value the caller passed to the function that needs the setting. Wins when not ``None``.
    default : str, optional
        Returned when neither the environment nor the config file has a value.
    """
    if explicit is not None and str(explicit) != "":
        return str(explicit)
    for var in SETTINGS[(section, key)]:
        value = os.environ.get(var)
        if value:
            return value
    parser = _parsed()
    if parser.has_option(section, key):
        value = parser.get(section, key).strip()
        if value:
            return value
    return default


def require_setting(section: str, key: str, explicit: object = None, *, what: str, argument: str) -> str:
    """Like :func:`get_setting`, but raise :class:`ConfigError` naming every way to set the value."""
    value = get_setting(section, key, explicit)
    if value is None:
        env = " or ".join(f"${v}" for v in SETTINGS[(section, key)])
        raise ConfigError(
            f"{what} is not configured. Pass {argument}=..., set {env}, "
            f"or add '{key} = ...' under [{section}] in {config_path()}."
        )
    return value
