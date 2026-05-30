"""Atomic line catalog.

The catalog is loaded once at module import from ``tahr/data/lines.csv`` (built
offline by ``scripts/build_lines_csv.py`` from ``tahr/data/atom.npy``). All
downstream code uses :data:`CATALOG` to look up line properties by tempname.

Tempname convention (matches the legacy package — see ``data/line_info.py`` in
the legacy):

* HI Lyman series: ``Ly`` followed by an English letter, mostly the first
  letter of each Greek-letter name — A=α, B=β, E=ε, Z=ζ, H=η, T=θ, I=ι, K=κ,
  L=λ, M=μ, N=ν, X=ξ, O=ο. **Two exceptions** at the 3rd/4th transitions,
  matching the legacy's quirky scheme:

  - ``LyD`` = 972.5368 Å (physically γ, the 3rd transition)
  - ``LyG`` = 949.7431 Å (physically δ, the 4th transition)

  (Yes, D and G are "swapped" relative to Greek-alphabet order. This is the
  legacy convention; we match it exactly so mask dicts ported from the legacy
  apply to the same physical transitions.)

* Singletons (one transition catalogued): just the ion name (e.g. ``CIII``,
  ``HeI``, ``PII``, ``FeIII``, ``SiIII``, ``NIII``).
* All other species: ``<Ion>_<N>`` where ``N`` is the 1-based atom.npy index
  for that ion (e.g. ``CIV_1`` = 1548.20 Å, ``OVI_2`` = 1037.62 Å).
"""

from __future__ import annotations

from dataclasses import dataclass
from importlib.resources import files
from typing import Iterable

import pandas as pd

__all__ = ["LineRef", "LineCatalog", "CATALOG"]


@dataclass(frozen=True)
class LineRef:
    """Properties of a single atomic transition."""

    tempname: str
    ion: str
    element_symbol: str
    lam0_aa: float
    gamma_hz: float
    f: float
    mass_amu: float


class LineCatalog:
    """Wraps the lines.csv dataframe with tempname-keyed lookup.

    The underlying ``pandas.DataFrame`` is available on ``.df`` for users who
    want bulk access; downstream code in ``tahr`` uses :meth:`lookup` and
    :meth:`lookup_many`.
    """

    df: pd.DataFrame

    def __init__(self, df: pd.DataFrame) -> None:
        required = {"tempname", "ion", "element_symbol", "lam0_aa", "gamma_hz", "f", "mass_amu"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"LineCatalog dataframe is missing columns: {sorted(missing)}")
        if df["tempname"].duplicated().any():
            dups = df.loc[df["tempname"].duplicated(), "tempname"].tolist()
            raise ValueError(f"Duplicate tempnames in catalog: {dups}")
        self.df = df.set_index("tempname", drop=False)

    @classmethod
    def load_default(cls) -> "LineCatalog":
        """Load the catalog bundled with the package."""
        path = files("tahr.data") / "lines.csv"
        with path.open("r") as fh:
            df = pd.read_csv(fh)
        return cls(df)

    def lookup(self, tempname: str) -> LineRef:
        """Return the :class:`LineRef` for ``tempname``.

        Raises
        ------
        KeyError
            If ``tempname`` is not in the catalog. The error message lists a few
            similar tempnames to help users diagnose typos.
        """
        if tempname not in self.df.index:
            close = sorted(
                t for t in self.df.index if t.lower().startswith(tempname.lower()[:2])
            )[:8]
            raise KeyError(
                f"tempname {tempname!r} not in catalog. "
                + (f"Did you mean one of: {close}?" if close else "Catalog has no similar entries.")
            )
        row = self.df.loc[tempname]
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

    def __contains__(self, tempname: str) -> bool:
        return tempname in self.df.index

    def __len__(self) -> int:
        return len(self.df)

    def __repr__(self) -> str:
        return f"<LineCatalog ({len(self)} transitions)>"


CATALOG: LineCatalog = LineCatalog.load_default()
"""Module-level singleton: the default line catalog."""
