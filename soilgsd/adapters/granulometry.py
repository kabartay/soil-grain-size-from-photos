"""Morphological granulometry: a size distribution of the visible grains, measured in millimetres.

A grey-level opening with a flat square of side ``d`` removes bright structures (grains, lit faces) narrower than ``d``;
a closing removes dark ones (gaps, shadows). The grey volume removed between consecutive sizes is the *pattern
spectrum*: how much of the image consists of structures with sizes between ``d_i`` and ``d_{i+1}``. Unlike
band-pass texture, it responds to whole grains, so it should carry the coarse end of the grading curve (2-63 mm).

All sizes are computed at the common scale. Flat square openings are separable min/max filters whose cost does not
depend on the size (0.04 s at 3 px, 0.09 s at 284 px on a 960 x 720 image), so no multi-resolution shortcut is
needed; an earlier version that opened shrunken copies lost contrast and returned zeros above 3.5 mm.

Feature groups, in vector order (``n`` = number of sizes):

==================  ===============================================================================  ======
group               meaning                                                                          length
==================  ===============================================================================  ======
bright spectrum     log share of grey volume removed by openings between consecutive sizes            n
dark spectrum       log share of grey volume removed by closings between consecutive sizes            n
bright residue      log share of grey volume left after the largest opening                          1
==================  ===============================================================================  ======

The first entry of each spectrum is the share removed by the smallest size alone.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage

from soilgsd.adapters.images import PhotoScaler
from soilgsd.adapters.texture import GreyArray, standardised_grey
from soilgsd.application.ports import FloatArray
from soilgsd.domain.errors import ConfigurationError
from soilgsd.domain.samples import Photo

_EPS = 1e-6


def _removed_shares(image: GreyArray, sides_px: list[int]) -> tuple[FloatArray, float]:
    """Share of ``image``'s volume (it is non-negative) removed by openings of each side, and what remains at the end.

    Openings by nested squares are monotone, so the shares are non-decreasing; ``maximum.accumulate`` guards against
    rounding.
    """
    total = float(image.mean()) + _EPS
    shares = []
    opened = image
    for side in sides_px:
        opened = ndimage.grey_opening(image, size=(side, side))
        shares.append(float((image - opened).mean()) / total)
    return np.maximum.accumulate(np.asarray(shares, dtype=np.float64)), float(opened.mean()) / total


def flatten(grey: GreyArray, ppm: float, sigma_mm: float) -> GreyArray:
    """Remove illumination gradients: subtract a Gaussian blur of ``sigma_mm`` and re-standardise (0 disables)."""
    if sigma_mm <= 0:
        return grey
    detail: GreyArray = grey - ndimage.gaussian_filter(grey, sigma_mm * ppm)
    out: GreyArray = (detail - detail.mean()) / (detail.std() + _EPS)
    return out


def pattern_spectrum(grey: GreyArray, ppm: float, sizes_mm: tuple[float, ...]) -> FloatArray:
    """Bright and dark pattern spectra plus the bright residue (see the module table).

    Args:
        grey: standardised grey image at ``ppm`` pixels per millimetre.
        ppm: pixels per millimetre of ``grey``.
        sizes_mm: increasing structuring-element sides in millimetres.
    """
    sides = [max(2, round(s * ppm)) for s in sizes_mm]
    bright, residue = _removed_shares(grey - grey.min(), sides)
    dark, _ = _removed_shares(grey.max() - grey, sides)  # closing of grey = opening of its inverse
    spectrum = np.concatenate([np.diff(bright, prepend=0.0), np.diff(dark, prepend=0.0), [residue]])
    return np.log(spectrum + _EPS)


@dataclass(frozen=True)
class GranulometryFeatures:
    """:class:`~soilgsd.application.ports.FeatureExtractor` of bright and dark pattern spectra in millimetres.

    Attributes:
        scaler: common scale, crop and cache of the input photos.
        sizes_mm: structuring-element sides, increasing; the defaults bracket the 0.63-63 mm support points.
        flatten_mm: Gaussian sigma of the illumination removed before measuring (0 keeps the image as it is).

    Raises:
        ConfigurationError: sizes not increasing and positive, or the smallest under two pixels at the common scale.
    """

    scaler: PhotoScaler = field(default_factory=PhotoScaler)
    sizes_mm: tuple[float, ...] = (0.63, 1.0, 2.0, 3.5, 6.3, 11.0, 20.0, 35.0, 63.0)
    flatten_mm: float = 0.0

    def __post_init__(self) -> None:
        if len(self.sizes_mm) < 2 or self.sizes_mm[0] <= 0 or any(b <= a for a, b in itertools.pairwise(self.sizes_mm)):
            raise ConfigurationError(f"sizes_mm must be at least two increasing positive values, got {self.sizes_mm}")
        if self.sizes_mm[0] * self.scaler.spec.target_ppm < 2:
            raise ConfigurationError(f"smallest size {self.sizes_mm[0]} mm is under 2 px at the common scale")
        if self.flatten_mm < 0:
            raise ConfigurationError(f"flatten_mm must be >= 0, got {self.flatten_mm}")

    @property
    def name(self) -> str:
        """Cache key covering every parameter."""
        sizes = "-".join(f"{s:g}" for s in self.sizes_mm)
        return f"granulometry_{self.scaler.spec.tag}_d{sizes}" + (f"_f{self.flatten_mm:g}" if self.flatten_mm else "")

    @property
    def width(self) -> int:
        """Length of the feature vector."""
        return 2 * len(self.sizes_mm) + 1

    def extract(self, photo: Photo) -> FloatArray:
        """Feature vector of one photo (length :attr:`width`)."""
        ppm = self.scaler.spec.target_ppm
        grey = flatten(standardised_grey(self.scaler.load(photo)), ppm, self.flatten_mm)
        return pattern_spectrum(grey, ppm, self.sizes_mm)


def visible_quantile_mm(features: FloatArray, sizes_mm: tuple[float, ...], q: float = 0.5) -> float:
    """Size (mm) below which a share ``q`` of the bright pattern spectrum lies, interpolated on the log-size axis.

    Args:
        features: a :class:`GranulometryFeatures` vector (or a mean of several) built with ``sizes_mm``.
        sizes_mm: the extractor's sizes.
        q: quantile in (0, 1).

    Raises:
        ConfigurationError: ``q`` outside (0, 1) or a vector of the wrong length.
    """
    if not 0 < q < 1:
        raise ConfigurationError(f"q must be in (0, 1), got {q}")
    if len(features) != 2 * len(sizes_mm) + 1:
        raise ConfigurationError(f"{len(features)} features do not match {len(sizes_mm)} sizes")
    mass = np.exp(np.asarray(features[: len(sizes_mm)], dtype=np.float64))
    cumulative = np.cumsum(mass) / mass.sum()
    return float(10 ** np.interp(q, cumulative, np.log10(sizes_mm)))
