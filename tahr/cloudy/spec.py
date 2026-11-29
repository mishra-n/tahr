"""Grid specification and Cloudy input rendering.

A :class:`GridSpec` is the complete, serialisable description of a Cloudy grid: the axes
(redshift, ``log Z``, ``log n_H``, the stopping column and optionally ``log T``) plus the
physics switches in :class:`CloudySpec`. :func:`render_input` turns one grid point into the
text of a Cloudy input file. The text matches, byte for byte, the template of the
predecessor grid runner, so grids made with that runner can be re-rendered and diffed
against their stored inputs (the "golden inputs" gate).

Formatting rules inherited from the legacy runner (``cloudy_grid_runner.py``):

* file prefixes use ``f"{v:.4f}".rstrip("0").rstrip(".")`` -> ``NH=15``, ``nh=-2``, ``Z=-0.2``;
* the input body uses plain ``str(float)`` -> ``stop column 15.0 log``, ``hden -2.25 log``;
* axis values come from :func:`custom_arange`, which rounds every step to 6 decimals,
  replaces ``-0.0`` by ``0.0`` and appends the end point when the last step overshoots.
"""

from __future__ import annotations

import itertools
import math
import re
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

import numpy as np

__all__ = [
    "AXIS_ORDER",
    "STOP_LABEL",
    "custom_arange",
    "format_prefix_value",
    "GridAxes",
    "CloudySpec",
    "GridSpec",
    "point_prefix",
    "point_from_prefix",
    "uvb_command",
    "render_input",
]

#: Canonical axis order; ``points()`` iterates the Cartesian product in this order.
AXIS_ORDER: tuple[str, ...] = ("z", "logZ", "lognH", "logNHI", "logNH", "logT")

#: Stop mode -> file-prefix label of the column axis.
STOP_LABEL: Mapping[str, str] = {"neutral": "NHI", "total": "NH"}

_PREFIX_RE = re.compile(
    r"^z=(?P<z>-?[\d.]+)Z=(?P<Z>-?[\d.]+)nh=(?P<nh>-?[\d.]+)"
    r"(?P<stop>NHI|NH)=(?P<n>-?[\d.]+)(?:T=(?P<T>-?[\d.]+))?$"
)


def custom_arange(start: float, stop: float, step: float, *, decimals: int = 6) -> np.ndarray:
    """Verbatim port of the legacy axis constructor (inclusive end point, clean rounding)."""
    if step <= 0:
        raise ValueError("step must be positive in custom_arange")
    values = [float(start)]
    next_val = float(start)
    while True:
        next_val = round(next_val + step, decimals)
        if next_val >= stop - 10 ** (-decimals - 2):
            break
        if next_val == -0.0:
            next_val = 0.0
        values.append(next_val)
    if not math.isclose(values[-1], stop, rel_tol=0, abs_tol=10 ** (-decimals)) and stop > values[-1]:
        values.append(round(float(stop), decimals))
    return np.asarray(values, dtype=float)


def format_prefix_value(value: float, digits: int = 4) -> str:
    """Legacy prefix number format: ``15.0 -> "15"``, ``-2.25 -> "-2.25"``, ``0.1 -> "0.1"``."""
    text = f"{float(value):.{digits}f}".rstrip("0").rstrip(".")
    return "0" if text in ("", "-0") else text


def _as_axis(values: Any, name: str) -> tuple[float, ...]:
    arr = np.asarray(values, dtype=float).ravel()
    if arr.size == 0:
        raise ValueError(f"axis {name!r} is empty")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"axis {name!r} has non-finite values")
    if arr.size > 1 and not np.all(np.diff(arr) > 0):
        raise ValueError(f"axis {name!r} must be strictly increasing")
    return tuple(float(v) for v in arr)


@dataclass(frozen=True)
class GridAxes:
    """Grid axes in log10 units (``z`` linear). Exactly one of ``logNHI``/``logNH`` is set."""

    z: tuple[float, ...]
    logZ: tuple[float, ...]
    lognH: tuple[float, ...]
    logNHI: tuple[float, ...] | None = None
    logNH: tuple[float, ...] | None = None
    logT: tuple[float, ...] | None = None

    def __post_init__(self) -> None:
        for name in ("z", "logZ", "lognH"):
            object.__setattr__(self, name, _as_axis(getattr(self, name), name))
        for name in ("logNHI", "logNH", "logT"):
            val = getattr(self, name)
            if val is not None:
                object.__setattr__(self, name, _as_axis(val, name))
        if (self.logNHI is None) == (self.logNH is None):
            raise ValueError("GridAxes needs exactly one of logNHI (stop neutral column) or logNH (stop column)")

    @classmethod
    def from_ranges(cls, **ranges: Any) -> "GridAxes":
        """Build axes from ``(start, stop, step)`` tuples, ``{"start","stop","step"}`` dicts or lists."""
        kwargs = {}
        for name, spec in ranges.items():
            if name not in AXIS_ORDER:
                raise ValueError(f"unknown axis {name!r}; known: {AXIS_ORDER}")
            kwargs[name] = _expand_axis_spec(spec, name)
        return cls(**kwargs)

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(n for n in AXIS_ORDER if getattr(self, n) is not None)

    def values(self, name: str) -> np.ndarray:
        val = getattr(self, name)
        if val is None:
            raise KeyError(f"axis {name!r} is not part of these axes ({self.names})")
        return np.asarray(val, dtype=float)

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(len(getattr(self, n)) for n in self.names)

    @property
    def n_points(self) -> int:
        return int(np.prod(self.shape))

    def to_dict(self) -> dict[str, list[float]]:
        return {n: list(getattr(self, n)) for n in self.names}


def _expand_axis_spec(spec: Any, name: str) -> tuple[float, ...]:
    if isinstance(spec, Mapping):
        if {"start", "stop", "step"} <= set(spec):
            return tuple(custom_arange(float(spec["start"]), float(spec["stop"]), float(spec["step"])))
        if "values" in spec:
            return _as_axis(spec["values"], name)
        raise ValueError(f"axis {name!r}: dict needs start/stop/step or values")
    if isinstance(spec, tuple) and len(spec) == 3 and all(isinstance(v, (int, float)) for v in spec):
        return tuple(custom_arange(float(spec[0]), float(spec[1]), float(spec[2])))
    return _as_axis(spec, name)


@dataclass(frozen=True)
class CloudySpec:
    """Physics and output switches shared by every point of a grid.

    ``uvb`` is the Cloudy ``table`` name (``"HM12"``, ``"HM05"``, ``"KS19"``) or ``None`` for
    no background (CIE grids); ``uvb_z`` overrides the redshift passed to the table (the legacy
    ``uvb_reference_redshift``), otherwise the point's own ``z`` is used; ``uvb_command`` is a
    verbatim replacement for the table line (``"{z}"`` is substituted) for custom SEDs.
    ``stop_column_guard_log`` adds a second ``stop column`` criterion that caps the total
    hydrogen column (and therefore the run time) of ``stop neutral column`` grids.
    """

    uvb: str | None = "HM12"
    uvb_z: float | None = None
    uvb_scale: float | None = None
    ks19_q: int = 18
    uvb_command: str | None = None
    include_cmb: bool = True
    radius_log_cm: float = 30.0
    temperature_floor_logK: float | None = 3.7
    cie: bool = False
    stop_column_guard_log: float | None = None
    save_averages: bool = True
    save_heating_cooling: bool = False
    extra_commands: tuple[str, ...] = ()
    title: str = "CGM"

    def __post_init__(self) -> None:
        object.__setattr__(self, "extra_commands", tuple(str(c) for c in self.extra_commands))
        if self.uvb is not None and self.uvb.upper() == "KS19" and not 14 <= int(self.ks19_q) <= 20:
            raise ValueError("KS19 Q must be between 14 and 20")

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["extra_commands"] = list(self.extra_commands)
        return d

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "CloudySpec":
        return cls(**{k: (tuple(v) if k == "extra_commands" else v) for k, v in dict(d).items()})


@dataclass(frozen=True)
class GridSpec:
    """Axes + physics + a name. ``stop`` is ``"neutral"`` (log N_HI axis) or ``"total"`` (log N_H)."""

    name: str
    axes: GridAxes
    cloudy: CloudySpec = field(default_factory=CloudySpec)
    stop: str = "neutral"

    def __post_init__(self) -> None:
        if self.stop not in STOP_LABEL:
            raise ValueError(f"stop must be 'neutral' or 'total', got {self.stop!r}")
        if self.stop == "neutral" and self.axes.logNHI is None:
            raise ValueError("stop='neutral' needs a logNHI axis")
        if self.stop == "total" and self.axes.logNH is None:
            raise ValueError("stop='total' needs a logNH axis")
        if self.cloudy.cie and self.axes.logT is None:
            raise ValueError("a CIE grid needs a logT axis")
        if not re.match(r"^[A-Za-z0-9_.\-]+$", self.name):
            raise ValueError(f"grid name {self.name!r} must be filesystem-safe")

    @property
    def stop_axis(self) -> str:
        return "logNHI" if self.stop == "neutral" else "logNH"

    @property
    def stop_label(self) -> str:
        return STOP_LABEL[self.stop]

    @property
    def axis_names(self) -> tuple[str, ...]:
        return self.axes.names

    @property
    def shape(self) -> tuple[int, ...]:
        return self.axes.shape

    @property
    def n_points(self) -> int:
        return self.axes.n_points

    def points(self) -> Iterator[dict[str, float]]:
        """Grid points in Cartesian-product order over :attr:`axis_names` (matches ``np.ndindex``)."""
        names = self.axis_names
        for combo in itertools.product(*(getattr(self.axes, n) for n in names)):
            yield dict(zip(names, combo))

    def point_at(self, index: Sequence[int]) -> dict[str, float]:
        return {n: float(getattr(self.axes, n)[i]) for n, i in zip(self.axis_names, index)}

    def prefix(self, point: Mapping[str, float]) -> str:
        return point_prefix(point, self.stop)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "stop": self.stop,
            "axes": self.axes.to_dict(),
            "cloudy": self.cloudy.to_dict(),
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "GridSpec":
        axes = GridAxes.from_ranges(**dict(d["axes"]))
        cloudy = CloudySpec.from_dict(d.get("cloudy", {}))
        return cls(name=str(d["name"]), axes=axes, cloudy=cloudy, stop=str(d.get("stop", "neutral")))

    def yaml_text(self) -> str:
        import yaml

        return yaml.safe_dump(self.to_dict(), sort_keys=False, default_flow_style=None)

    def to_yaml(self, path: str | Path) -> Path:
        path = Path(path)
        path.write_text(self.yaml_text())
        return path

    @classmethod
    def from_yaml(cls, path: str | Path) -> "GridSpec":
        import yaml

        with open(path) as fh:
            return cls.from_dict(yaml.safe_load(fh))

    def with_axes(self, **ranges: Any) -> "GridSpec":
        """Copy with some axes replaced (ranges as in :meth:`GridAxes.from_ranges`)."""
        current = self.axes.to_dict()
        current.update(ranges)
        return replace(self, axes=GridAxes.from_ranges(**current))


def point_prefix(point: Mapping[str, float], stop: str) -> str:
    """``z=0.1Z=0.1nh=-2.25NH=15.5[T=4.5]`` -- the legacy file prefix for one grid point."""
    label = STOP_LABEL[stop]
    axis = "logNHI" if stop == "neutral" else "logNH"
    parts = [
        f"z={format_prefix_value(point['z'])}",
        f"Z={format_prefix_value(point['logZ'])}",
        f"nh={format_prefix_value(point['lognH'])}",
        f"{label}={format_prefix_value(point[axis])}",
    ]
    if point.get("logT") is not None:
        parts.append(f"T={format_prefix_value(point['logT'])}")
    return "".join(parts)


def point_from_prefix(prefix: str) -> dict[str, float]:
    """Inverse of :func:`point_prefix` (stem only; ``.in``/``.col`` suffixes are stripped)."""
    stem = str(prefix)
    for suffix in (".in", ".col", ".out", ".avr", ".heat", ".cool", ".outdigest", ".gz"):
        if stem.endswith(suffix):
            stem = stem[: -len(suffix)]
    m = _PREFIX_RE.match(stem)
    if m is None:
        raise ValueError(f"not a grid-point prefix: {prefix!r}")
    point = {"z": float(m["z"]), "logZ": float(m["Z"]), "lognH": float(m["nh"])}
    point["logNHI" if m["stop"] == "NHI" else "logNH"] = float(m["n"])
    if m["T"] is not None:
        point["logT"] = float(m["T"])
    return point


def uvb_command(cloudy: CloudySpec, z: float) -> str | None:
    """The ``table ...`` line for a point at redshift ``z`` (``None`` when no background)."""
    if cloudy.uvb_command:
        return cloudy.uvb_command.format(z=z)
    if cloudy.uvb is None:
        return None
    z_use = cloudy.uvb_z if cloudy.uvb_z is not None else z
    name = cloudy.uvb
    if name.upper() == "KS19" and (cloudy.uvb_scale is not None or int(cloudy.ks19_q) != 18):
        scale = 1.0 if cloudy.uvb_scale is None else float(cloudy.uvb_scale)
        return f"table KS19 redshift {z_use} {scale} {int(cloudy.ks19_q)}"
    return f"table {name} redshift {z_use}"


def render_input(spec: GridSpec, point: Mapping[str, float]) -> str:
    """Cloudy input text for one grid point (trailing newline included)."""
    c = spec.cloudy
    prefix = spec.prefix(point)
    z = point["z"]
    logT = point.get("logT")
    stop_value = point[spec.stop_axis]

    lines: list[str] = [f"title {c.title}"]
    if c.cie:
        if c.include_cmb:
            lines.append(f"cmb redshift {z}")
        table = uvb_command(c, z)
        if table:
            lines.append(table)
        lines.append(f"coronal {logT} log")
    else:
        if c.include_cmb:
            lines.append(f"cmb redshift {z}")
        table = uvb_command(c, z)
        if table:
            lines.append(table)
    lines.append(f"metals {point['logZ']} log")
    lines.append(f"hden {point['lognH']} log")
    lines.append(f"radius {c.radius_log_cm}")
    if not c.cie:
        if logT is not None:
            lines.append(f"constant temperature {logT} log")
        elif c.temperature_floor_logK is not None:
            lines.append(f"set temperature floor {c.temperature_floor_logK}")
    if spec.stop == "neutral":
        lines.append(f"stop neutral column {stop_value} log")
    else:
        lines.append(f"stop column {stop_value} log")
    if c.stop_column_guard_log is not None and spec.stop == "neutral":
        lines.append(f"stop column {c.stop_column_guard_log} log")
    lines.append("double optical depths")
    lines.append("set trim -20")
    lines.append(f'save species column density last "{prefix}.col" all')
    if c.save_averages:
        lines.extend(
            [
                f'save averages, "{prefix}.avr" last no clobber',
                "temperature, hydrogen 1 over volume",
                "end of averages",
            ]
        )
    if c.save_heating_cooling:
        lines.extend([f'save heating "{prefix}.heat" last', f'save cooling "{prefix}.cool" last'])
    lines.extend(c.extra_commands)
    lines.append("iterate to convergence")
    lines.append("")
    return "\n".join(lines)
