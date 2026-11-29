"""Joint fits over several datasets that share ONE set of absorbers.

Why this exists: some instruments observe the same wavelengths more than once, on
different detectors with different wavelength zero points, resolutions and flux
calibrations -- FUSE's two LiF channels being the motivating case. Coadding them
resamples the pixels (correlating neighbours, which the Gaussian likelihood assumes
independent), freezes the channel offsets instead of marginalizing them, and mixes
resolutions; the FUSE handbook says not to do it when resolution matters. A
:class:`tahr.Spectrum` cannot hold them either: it requires one strictly increasing
grid, and :class:`tahr.WaveOffset` selects pixels by wavelength VALUE, so two
channels at the same wavelength could not carry different offsets.

A :class:`JointPipeline` holds the shared absorbers plus, per dataset, its own
continuum mosaic and LSF, and the fitted wavelength offsets (declared once,
assigned to datasets by name -- so two segments of one channel share an offset).
``view(k)`` returns dataset ``k`` as an ordinary :class:`AbsorptionPipeline`;
every per-dataset computation (forward model, VarPro design matrix, plotting) runs
on that view, and the joint log-likelihood is the SUM over datasets, the joint LM
residual the CONCATENATION.

Data stay outside the model, as everywhere in tahr: pass a sequence of spectra and
a sequence of window sets (one per dataset, same order as the labels) wherever a
single spectrum/windows pair is accepted (:func:`tahr.least_squares_fit`,
:func:`tahr.mcmc_fit`).

Flat parameter order (the contract in :mod:`tahr._params`): absorbers, then each
dataset's continuum pieces in dataset order, then the offsets. Continuum pieces are
numbered GLOBALLY across datasets (``continuum_{p}_...``), so every name-based
consumer (registry, priors, the NumPy twin) works unchanged.
"""

from __future__ import annotations

from collections.abc import Sequence

import equinox as eqx

from .continuum import ContinuumMosaic
from .lsf import IdentityLSF, InstrumentLSF
from .pipeline import AbsorptionPipeline

__all__ = ["JointPipeline", "make_joint_pipeline", "is_joint", "has_continuum",
           "all_continuum_pieces"]


class JointPipeline(eqx.Module):
    """Shared absorbers + per-dataset continuum/LSF + offsets shared by name.

    Fields are declared in flat-parameter order (absorbers, continua, offsets);
    ``lsfs`` holds only static fields and contributes no leaves.
    """

    absorbers: tuple
    continua: tuple                       # per dataset: ContinuumMosaic | None
    lsfs: tuple                           # per dataset: InstrumentLSF | IdentityLSF
    # Declared LAST among the leaf-carrying fields, as in AbsorptionPipeline.
    wave_offsets: tuple = ()
    labels: tuple = eqx.field(static=True, default=())
    offset_map: tuple = eqx.field(static=True, default=())   # per dataset: offset indices

    def __check_init__(self) -> None:
        n = len(self.labels)
        if n == 0:
            raise ValueError("JointPipeline needs at least one dataset")
        if not (len(self.continua) == len(self.lsfs) == len(self.offset_map) == n):
            raise ValueError("labels, continua, lsfs and offset_map must have one entry "
                             "per dataset")
        if len(set(self.labels)) != n:
            raise ValueError(f"dataset labels must be unique, got {self.labels}")
        for k, idx in enumerate(self.offset_map):
            for i in idx:
                if not 0 <= i < len(self.wave_offsets):
                    raise ValueError(f"dataset {self.labels[k]!r}: offset index {i} out of range")

    @property
    def n_datasets(self) -> int:
        """Number of datasets (spectra) the pipeline spans."""
        return len(self.labels)

    def view(self, k: int) -> AbsorptionPipeline:
        """Dataset ``k`` as an ordinary single-spectrum pipeline (shares leaves)."""
        return AbsorptionPipeline(
            absorbers=self.absorbers, continuum=self.continua[k], lsf=self.lsfs[k],
            wave_offsets=tuple(self.wave_offsets[i] for i in self.offset_map[k]))

    def views(self) -> tuple[AbsorptionPipeline, ...]:
        """:meth:`view` of every dataset, in dataset order."""
        return tuple(self.view(k) for k in range(self.n_datasets))

    def piece_offsets(self) -> tuple[int, ...]:
        """Global index of each dataset's first continuum piece."""
        out, n = [], 0
        for c in self.continua:
            out.append(n)
            n += 0 if c is None else len(c.pieces)
        return tuple(out)

    def index_of(self, label: str) -> int:
        """Dataset index of ``label`` (``ValueError`` if absent)."""
        return self.labels.index(label)

    def __call__(self, wavelengths_aa):
        raise TypeError("a JointPipeline has no single wavelength grid; evaluate "
                        "dataset k with pipeline.view(k)(wavelengths)")


def make_joint_pipeline(absorbers: Sequence, *, labels: Sequence[str],
                        continua: Sequence[ContinuumMosaic | None],
                        lsfs: Sequence[InstrumentLSF | IdentityLSF | None],
                        wave_offsets: Sequence = (),
                        offsets_by_dataset: Sequence[Sequence[str]] | None = None
                        ) -> JointPipeline:
    """Assemble a :class:`JointPipeline`.

    ``offsets_by_dataset[k]`` lists the NAMES of the offsets (from ``wave_offsets``)
    that apply to dataset ``k``; an offset listed for several datasets is ONE
    parameter shared by all of them. Leave a dataset's list empty to make it the
    velocity reference (an offset on every dataset is degenerate with the absorber
    velocities -- see :mod:`tahr.waveoffset`). ``None`` LSF means no convolution.
    """
    labels = tuple(str(s) for s in labels)
    wave_offsets = tuple(wave_offsets)
    names = [o.name for o in wave_offsets]
    if len(set(names)) != len(names):
        raise ValueError(f"wave offset names must be unique, got {names}")
    if offsets_by_dataset is None:
        offsets_by_dataset = [()] * len(labels)
    if len(offsets_by_dataset) != len(labels):
        raise ValueError("offsets_by_dataset needs one entry per dataset")
    offset_map = []
    for k, sel in enumerate(offsets_by_dataset):
        idx = []
        for nm in sel:
            if nm not in names:
                raise ValueError(f"dataset {labels[k]!r}: unknown offset {nm!r} (have {names})")
            idx.append(names.index(nm))
        offset_map.append(tuple(idx))
    used = {i for idx in offset_map for i in idx}
    unused = [names[i] for i in range(len(names)) if i not in used]
    if unused:
        raise ValueError(f"wave offsets assigned to no dataset (they would be "
                         f"unconstrained parameters): {unused}")
    return JointPipeline(
        absorbers=tuple(absorbers), continua=tuple(continua),
        lsfs=tuple(IdentityLSF() if l is None else l for l in lsfs),
        wave_offsets=wave_offsets, labels=labels, offset_map=tuple(offset_map))


def is_joint(pipeline) -> bool:
    """True if ``pipeline`` is a :class:`JointPipeline`."""
    return isinstance(pipeline, JointPipeline)


def has_continuum(pipeline) -> bool:
    """True if the pipeline (any dataset, for a joint pipeline) has a continuum."""
    if is_joint(pipeline):
        return any(c is not None for c in pipeline.continua)
    return pipeline.continuum is not None


def all_continuum_pieces(pipeline) -> tuple:
    """Every continuum piece in GLOBAL (flat-parameter) order."""
    if is_joint(pipeline):
        return tuple(p for c in pipeline.continua if c is not None for p in c.pieces)
    return tuple(pipeline.continuum.pieces) if pipeline.continuum is not None else ()


def as_dataset_lists(pipeline, spectrum, windows):
    """Normalize ``(spectrum, windows)`` to per-dataset lists for a JointPipeline."""
    from .spectrum import Spectrum
    if isinstance(spectrum, Spectrum) or not isinstance(spectrum, Sequence):
        raise TypeError("a JointPipeline needs a SEQUENCE of spectra (one per dataset)")
    spectra, wins = list(spectrum), list(windows)
    n = pipeline.n_datasets
    if len(spectra) != n or len(wins) != n:
        raise ValueError(f"JointPipeline has {n} datasets {pipeline.labels}; got "
                         f"{len(spectra)} spectra and {len(wins)} window sets")
    for k, (s, l) in enumerate(zip(spectra, pipeline.lsfs)):
        if isinstance(l, InstrumentLSF) and int(l.n_wave) != len(s.wave_aa):
            raise ValueError(f"dataset {pipeline.labels[k]!r}: LSF built for {l.n_wave} "
                             f"pixels but the spectrum has {len(s.wave_aa)}")
    return spectra, wins
