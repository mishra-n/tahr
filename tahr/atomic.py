"""Atomic line catalog.

The catalog is loaded once at module import from ``tahr/data/lines.csv`` (built offline by
``scripts/build_lines_csv.py`` from ``tahr/data/atom.npy``), together with the alias tables
in ``tahr/data/aliases/*.csv``. All downstream code uses :data:`CATALOG` to look up line
properties by name.

Line names
----------
Every transition is named ``<Ion>_<wavelength>``, the rest wavelength in Angstrom truncated
to an integer: ``HI_1215`` (Ly-alpha), ``CIV_1548``, ``OVI_1031``, ``SiIII_1206``. Where two
lines of one ion would share a name, each carries the shortest decimal expansion that tells
them apart, truncated rather than rounded (``HI_915.8``/``HI_915.3``,
``NI_1200.7``/``NI_1200.2``). Published names do not change when the catalog grows. This
canonical name is :attr:`LineRef.tempname`.

Aliases
-------
Other names resolve to a canonical name through alias tables with columns
``alias,tempname,status,note``. ``greek_lyman.csv`` gives the Greek-letter Lyman names:
``LyA`` = Ly-alpha = ``HI_1215``, ``LyB`` = ``HI_1025``, ``LyG`` = Ly-gamma = ``HI_972``,
``LyD`` = Ly-delta = ``HI_949``, ``LyE`` = ``HI_937``, and so on to ``LyO`` = ``HI_915.3``.
An alias with status ``deprecated`` resolves with a :class:`LegacyLineNameWarning`; one with
status ``blocked`` raises :class:`BlockedLineNameError`. Lookups, ``in`` tests, and
everything in tahr that takes a line name accept aliases; what tahr stores and reports is
always the canonical name.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from importlib.resources import files
from typing import Iterable, Mapping

import pandas as pd

__all__ = [
    "LineRef",
    "LineCatalog",
    "CATALOG",
    "LegacyLineNameWarning",
    "BlockedLineNameError",
]

_COLUMNS = ("tempname", "ion", "element_symbol", "lam0_aa", "gamma_hz", "f", "mass_amu")
_ALIAS_COLUMNS = ("alias", "tempname", "status", "note")
_ALIAS_STATUSES = ("ok", "deprecated", "blocked")
# Two rows with the same ion and rest wavelengths closer than this are the same transition.
_SAME_LINE_TOL_AA = 1e-3


class LegacyLineNameWarning(UserWarning):
    """A line name was resolved through a deprecated alias; use the canonical name instead."""


class BlockedLineNameError(ValueError):
    """A line name that is blocked because its meaning is ambiguous."""


@dataclass(frozen=True)
class LineRef:
    """Properties of a single atomic transition. ``tempname`` is the canonical name."""

    tempname: str
    ion: str
    element_symbol: str
    lam0_aa: float
    gamma_hz: float
    f: float
    mass_amu: float


def _alias_rows(aliases) -> list[dict]:
    if aliases is None:
        return []
    if isinstance(aliases, pd.DataFrame):
        rows = aliases.to_dict("records")
    else:
        rows = [dict(r) for r in aliases]
    out = []
    for r in rows:
        missing = [c for c in ("alias", "tempname", "status") if c not in r]
        if missing:
            raise ValueError(f"alias row {r} is missing {missing}")
        note = r.get("note", "")
        out.append({"alias": str(r["alias"]).strip(), "tempname": str(r["tempname"]).strip(),
                    "status": str(r["status"]).strip(),
                    "note": "" if note is None or (isinstance(note, float) and note != note)
                    else str(note), "source": str(r.get("source", ""))})
    return out


class LineCatalog:
    """Line table with name lookup.

    Parameters
    ----------
    df : pandas.DataFrame
        One row per transition, with columns ``tempname`` (the canonical name), ``ion``,
        ``element_symbol``, ``lam0_aa``, ``gamma_hz``, ``f`` and ``mass_amu``.
    aliases : DataFrame or iterable of mappings, optional
        Alias rows with ``alias``, ``tempname``, ``status`` (``ok``, ``deprecated`` or
        ``blocked``) and an optional ``note``. A ``blocked`` row wins over any other row for
        the same alias. Any other alias listed twice with different targets, an alias equal
        to a canonical name, or an alias pointing at a name the catalog does not have is an
        error.

    The table is available on ``.df`` for bulk access; tahr itself uses :meth:`lookup`,
    :meth:`lookup_many` and :meth:`canonical`.
    """

    df: pd.DataFrame

    def __init__(self, df: pd.DataFrame, aliases=None) -> None:
        missing = set(_COLUMNS) - set(df.columns)
        if missing:
            raise ValueError(f"LineCatalog dataframe is missing columns: {sorted(missing)}")
        if df["tempname"].duplicated().any():
            dups = df.loc[df["tempname"].duplicated(), "tempname"].tolist()
            raise ValueError(f"Duplicate tempnames in catalog: {dups}")
        self.df = df.set_index("tempname", drop=False)
        self._aliases: dict[str, tuple[str, str, str]] = {}
        self._blocked: dict[str, tuple[str, str]] = {}
        self._set_aliases(_alias_rows(aliases))

    # --- construction ---------------------------------------------------------------------

    def _set_aliases(self, rows: list[dict]) -> None:
        blocked: dict[str, tuple[str, str]] = {}
        for r in rows:
            if r["status"] not in _ALIAS_STATUSES:
                raise ValueError(f"alias {r['alias']!r}: unknown status {r['status']!r} "
                                 f"(expected one of {_ALIAS_STATUSES})")
            if r["status"] == "blocked":
                blocked.setdefault(r["alias"], (r["tempname"], r["note"]))
        aliases: dict[str, tuple[str, str, str]] = {}
        where: dict[str, str] = {}
        for r in rows:
            name, target = r["alias"], r["tempname"]
            if name in self.df.index:
                raise ValueError(f"alias {name!r} ({r['source'] or 'alias table'}) is also a "
                                 "canonical line name")
            if r["status"] == "blocked" or name in blocked:
                continue
            if target not in self.df.index:
                raise ValueError(f"alias {name!r} points at {target!r}, which is not in the catalog")
            if name in aliases and aliases[name][0] != target:
                raise ValueError(f"alias {name!r} has two targets: {aliases[name][0]!r} "
                                 f"({where[name] or 'alias table'}) and {target!r} "
                                 f"({r['source'] or 'alias table'})")
            aliases.setdefault(name, (target, r["status"], r["note"]))
            where.setdefault(name, r["source"])
        self._aliases = aliases
        self._blocked = blocked

    @staticmethod
    def read_aliases(paths: Iterable) -> list[dict]:
        """Alias rows from CSV files with columns ``alias,tempname,status,note``."""
        rows: list[dict] = []
        for path in paths:
            with open(path, newline="") if not hasattr(path, "open") else path.open("r") as fh:
                df = pd.read_csv(fh, dtype=str, keep_default_na=False)
            missing = set(_ALIAS_COLUMNS[:3]) - set(df.columns)
            if missing:
                raise ValueError(f"alias table {path} is missing columns {sorted(missing)}")
            for r in df.to_dict("records"):
                r["source"] = getattr(path, "name", str(path))
                rows.append(r)
        return rows

    @classmethod
    def from_files(cls, lines_csv, alias_files: Iterable = ()) -> "LineCatalog":
        """Build a catalog from a lines CSV and any number of alias CSVs."""
        with open(lines_csv, newline="") if not hasattr(lines_csv, "open") else lines_csv.open("r") as fh:
            df = pd.read_csv(fh)
        return cls(df, aliases=cls.read_aliases(alias_files))

    @classmethod
    def load_default(cls) -> "LineCatalog":
        """Load the catalog bundled with the package: ``lines.csv`` plus every
        ``aliases/*.csv`` present."""
        data = files("tahr.data")
        alias_dir = data / "aliases"
        alias_files = (sorted((p for p in alias_dir.iterdir() if p.name.endswith(".csv")),
                              key=lambda p: p.name)
                       if alias_dir.is_dir() else [])
        return cls.from_files(data / "lines.csv", alias_files)

    def extend(self, rows) -> None:
        """Add transitions to this catalog, in place.

        ``rows`` is a DataFrame or an iterable of mappings with the catalog's columns. A row
        whose name already denotes the same transition (same ion, rest wavelength within
        0.001 A) is skipped; a row whose name, canonical or alias, denotes a different
        transition is an error. Objects holding this catalog (``CATALOG`` is the default
        argument of the absorber, window and plotting builders) see the new rows.
        """
        new = rows.copy() if isinstance(rows, pd.DataFrame) else pd.DataFrame([dict(r) for r in rows])
        if new.empty:
            return
        missing = set(_COLUMNS) - set(new.columns)
        if missing:
            raise ValueError(f"extend: rows are missing columns {sorted(missing)}")
        dup = new["tempname"].duplicated(keep="first")
        for name in new.loc[dup, "tempname"].unique():
            same = new[new["tempname"] == name]
            if same["ion"].nunique() > 1 or float(same["lam0_aa"].astype(float).max() - same["lam0_aa"].astype(float).min()) > _SAME_LINE_TOL_AA:
                raise ValueError(f"extend: {name!r} is given for two different transitions")
        new = new[~dup]
        keep, clash = [], []
        for i, r in new.iterrows():
            name = str(r["tempname"])
            if name in self._blocked:
                clash.append(f"{name}: {self._blocked_message(name)}")
                continue
            target = name if name in self.df.index else self._aliases.get(name, (None,))[0]
            if target is None:
                keep.append(i)
                continue
            have = self.df.loc[target]
            if str(have["ion"]) != str(r["ion"]) or abs(float(have["lam0_aa"]) - float(r["lam0_aa"])) > _SAME_LINE_TOL_AA:
                clash.append(f"{name}: {r['ion']} {float(r['lam0_aa']):.4f} vs catalog {target} = "
                             f"{have['ion']} {float(have['lam0_aa']):.4f}")
        if clash:
            raise ValueError("extend: name already denotes another transition -> " + "; ".join(clash))
        if not keep:
            return
        add = new.loc[keep, list(_COLUMNS)]
        merged = pd.concat([self.df.reset_index(drop=True), add], ignore_index=True)
        self.df = merged.set_index("tempname", drop=False)

    # --- lookup ---------------------------------------------------------------------------

    def _blocked_message(self, name: str) -> str:
        target, note = self._blocked[name]
        msg = f"line name {name!r} is blocked"
        if note:
            msg += f": {note}"
        elif target:
            msg += f"; use {target!r}"
        return msg

    def _unknown_message(self, name: str) -> str:
        key = str(name).lower()[:2]
        close = sorted(t for t in list(self.df.index) + list(self._aliases)
                       if str(t).lower().startswith(key))[:8]
        return (f"tempname {name!r} not in catalog. "
                + (f"Did you mean one of: {close}?" if close else "Catalog has no similar entries."))

    def canonical(self, name: str, *, strict: bool = True) -> str:
        """The canonical name for ``name`` (a canonical name or an alias).

        Raises
        ------
        BlockedLineNameError
            If ``name`` is a blocked alias.
        KeyError
            If ``name`` is unknown and ``strict`` (otherwise it is returned unchanged).

        A deprecated alias resolves with a :class:`LegacyLineNameWarning`.
        """
        if name in self.df.index:
            return name
        if name in self._blocked:
            raise BlockedLineNameError(self._blocked_message(name))
        hit = self._aliases.get(name)
        if hit is None:
            if strict:
                raise KeyError(self._unknown_message(name))
            return name
        target, status, note = hit
        if status == "deprecated":
            warnings.warn(f"line name {name!r} is deprecated; use {target!r}"
                          + (f" ({note})" if note else ""), LegacyLineNameWarning, stacklevel=3)
        return target

    def lookup(self, tempname: str) -> LineRef:
        """Return the :class:`LineRef` for ``tempname`` (a canonical name or an alias).

        Raises
        ------
        KeyError
            If ``tempname`` is not in the catalog. The error message lists a few
            similar names to help users diagnose typos.
        BlockedLineNameError
            If ``tempname`` is a blocked alias.
        """
        row = self.df.loc[self.canonical(tempname)]
        return LineRef(
            tempname=str(row["tempname"]),
            ion=str(row["ion"]),
            element_symbol=str(row["element_symbol"]),
            lam0_aa=float(row["lam0_aa"]),
            gamma_hz=float(row["gamma_hz"]),
            f=float(row["f"]),
            mass_amu=float(row["mass_amu"]),
        )

    def lookup_many(self, tempnames: Iterable[str]) -> tuple[LineRef, ...]:
        return tuple(self.lookup(t) for t in tempnames)

    def canonical_keys(self, mapping: Mapping, what: str = "mapping") -> dict:
        """``mapping`` with every line-name key replaced by its canonical name.

        Keys that are not strings (and the string ``"default"``) are kept as they are. Two
        keys naming the same line are an error; an unknown name raises ``KeyError``.
        """
        out: dict = {}
        for k, v in mapping.items():
            c = self.canonical(k) if isinstance(k, str) and k != "default" else k
            if c in out:
                raise ValueError(f"{what}: two keys name the line {c!r}")
            out[c] = v
        return out

    @property
    def aliases(self) -> dict[str, str]:
        """``{alias: canonical name}`` for every alias that resolves (blocked ones excluded)."""
        return {a: t for a, (t, _s, _n) in self._aliases.items()}

    def __contains__(self, tempname) -> bool:
        """True for a canonical name or a resolvable alias. A blocked alias raises
        :class:`BlockedLineNameError`, so that it cannot be silently filtered out."""
        if tempname in self.df.index or tempname in self._aliases:
            return True
        if tempname in self._blocked:
            raise BlockedLineNameError(self._blocked_message(tempname))
        return False

    def __len__(self) -> int:
        return len(self.df)

    def __repr__(self) -> str:
        return f"<LineCatalog ({len(self)} transitions)>"


CATALOG: LineCatalog = LineCatalog.load_default()
"""Module-level singleton: the default line catalog."""
