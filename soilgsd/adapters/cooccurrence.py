"""Second-order texture: grey-level co-occurrence (GLCM) statistics and rotation-invariant local binary patterns.

Both are measured at distances given in millimetres on the common-scale photo of
:class:`~soilgsd.adapters.images.PhotoScaler`, after the per-photo grey standardisation of
:func:`~soilgsd.adapters.texture.standardised_grey`, so exposure and camera scale do not enter. They complement the
first-order band energies of :mod:`soilgsd.adapters.texture` with how grey levels pair up across a distance (GLCM) and
the local shape of the grey surface (LBP). Implemented with numpy and scipy only.

Feature groups, in vector order:

=========  ===========================================================================  =====================
group      meaning                                                                      length
=========  ===========================================================================  =====================
glcm       contrast, homogeneity, log energy, correlation per distance (4 directions)  4 x n_distances
lbp        log share of each rotation-invariant uniform pattern (P = 8) per radius      10 x n_radii
=========  ===========================================================================  =====================
"""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray
from scipy import ndimage

from soilgsd.adapters.images import PhotoScaler
from soilgsd.adapters.texture import GreyArray, standardised_grey
from soilgsd.application.ports import FloatArray
from soilgsd.domain.errors import ConfigurationError
from soilgsd.domain.samples import Photo

_EPS = 1e-6
_LBP_POINTS = 8
LBP_BINS = _LBP_POINTS + 2
"""Rotation-invariant uniform codes: 0..P for uniform patterns, P + 1 for all others."""


def quantise(grey: GreyArray, levels: int, clip_sd: float = 2.5) -> NDArray[np.intp]:
    """Map a standardised grey image to integer levels 0..levels-1 over [-clip_sd, +clip_sd].

    Raises:
        ConfigurationError: fewer than 2 levels or a non-positive clip.
    """
    if levels < 2 or clip_sd <= 0:
        raise ConfigurationError(f"need levels >= 2 and clip_sd > 0, got {levels}, {clip_sd}")
    scaled = (np.clip(grey, -clip_sd, clip_sd) + clip_sd) / (2 * clip_sd)
    return np.minimum((scaled * levels).astype(np.intp), levels - 1)


def glcm(levels_img: NDArray[np.intp], offset: tuple[int, int], levels: int) -> FloatArray:
    """Symmetric, normalised co-occurrence matrix of grey levels for one pixel offset ``(dy, dx)``.

    Raises:
        ConfigurationError: the offset does not fit inside the image.
    """
    dy, dx = offset
    h, w = levels_img.shape
    if abs(dy) >= h or abs(dx) >= w:
        raise ConfigurationError(f"offset {offset} does not fit an image of {levels_img.shape}")
    a = levels_img[max(0, -dy) : h - max(0, dy), max(0, -dx) : w - max(0, dx)]
    b = levels_img[max(0, dy) : h - max(0, -dy), max(0, dx) : w - max(0, -dx)]
    counts = np.bincount((a * levels + b).ravel(), minlength=levels * levels).reshape(levels, levels)
    matrix = (counts + counts.T).astype(np.float64)
    out: FloatArray = matrix / matrix.sum()
    return out


def glcm_stats(matrix: FloatArray) -> FloatArray:
    """Contrast, homogeneity, log energy (angular second moment) and correlation of a normalised GLCM."""
    n = matrix.shape[0]
    i, j = np.indices((n, n), dtype=np.float64)
    contrast = float((matrix * (i - j) ** 2).sum())
    homogeneity = float((matrix / (1.0 + (i - j) ** 2)).sum())
    energy = float(np.log((matrix**2).sum() + _EPS))
    mu = float((matrix * i).sum())
    var = float((matrix * (i - mu) ** 2).sum())
    correlation = float((matrix * (i - mu) * (j - mu)).sum() / (var + _EPS))
    return np.array([np.log(contrast + _EPS), homogeneity, energy, correlation], dtype=np.float64)


def direction_offsets(distance_px: int) -> list[tuple[int, int]]:
    """Offsets at 0, 45, 90 and 135 degrees whose length is closest to ``distance_px`` (at least 1 px)."""
    d = max(1, int(distance_px))
    diag = max(1, round(d / np.sqrt(2)))
    return [(0, d), (diag, diag), (d, 0), (diag, -diag)]


def lbp_histogram(grey: GreyArray, radius_px: float) -> FloatArray:
    """Log share of each rotation-invariant uniform LBP code (P = 8, bilinear neighbours at ``radius_px``).

    Border pixels within ``ceil(radius_px)`` of the edge are excluded.

    Raises:
        ConfigurationError: radius below 1 px or too large for the image.
    """
    if radius_px < 1:
        raise ConfigurationError(f"LBP radius must be at least 1 px, got {radius_px}")
    margin = int(np.ceil(radius_px))
    h, w = grey.shape
    if 2 * margin >= min(h, w):
        raise ConfigurationError(f"LBP radius {radius_px} px too large for an image of {grey.shape}")
    centre = grey[margin : h - margin, margin : w - margin]
    bits = []
    for k in range(_LBP_POINTS):
        angle = 2 * np.pi * k / _LBP_POINTS
        shifted = ndimage.shift(grey, (-radius_px * np.sin(angle), radius_px * np.cos(angle)), order=1, mode="nearest")
        bits.append(shifted[margin : h - margin, margin : w - margin] >= centre)
    stack = np.stack(bits).astype(np.int8)
    transitions = np.abs(np.diff(np.concatenate([stack, stack[:1]]), axis=0)).sum(axis=0)
    codes = np.where(transitions <= 2, stack.sum(axis=0), _LBP_POINTS + 1)
    shares = np.bincount(codes.ravel(), minlength=LBP_BINS) / codes.size
    return np.log(shares.astype(np.float64) + _EPS)


@dataclass(frozen=True)
class CooccurrenceFeatures:
    """:class:`~soilgsd.application.ports.FeatureExtractor` of GLCM and LBP statistics at millimetre distances.

    Attributes:
        scaler: common scale, crop and cache of the input photos.
        glcm_mm: co-occurrence distances (each averaged over 4 directions); empty to skip GLCM.
        lbp_mm: LBP radii; empty to skip LBP.
        levels: grey levels of the GLCM quantisation.

    Raises:
        ConfigurationError: both groups empty, non-increasing or non-positive distances, a distance under 1 px at
            the common scale, or fewer than 2 levels.
    """

    scaler: PhotoScaler = field(default_factory=PhotoScaler)
    glcm_mm: tuple[float, ...] = (0.5, 1.0, 2.0, 4.0, 8.0)
    lbp_mm: tuple[float, ...] = (0.5, 2.0)
    levels: int = 16

    def __post_init__(self) -> None:
        if not self.glcm_mm and not self.lbp_mm:
            raise ConfigurationError("at least one of glcm_mm and lbp_mm must be non-empty")
        ppm = self.scaler.spec.target_ppm
        for label, values in (("glcm_mm", self.glcm_mm), ("lbp_mm", self.lbp_mm)):
            if any(b <= a for a, b in itertools.pairwise(values)) or any(v * ppm < 1 for v in values):
                raise ConfigurationError(f"{label} must increase and be at least 1 px at {ppm} px/mm, got {values}")
        if self.levels < 2:
            raise ConfigurationError(f"levels must be at least 2, got {self.levels}")

    @property
    def name(self) -> str:
        """Cache key covering every parameter."""

        def join(values: Sequence[float]) -> str:
            return "-".join(f"{v:g}" for v in values) or "none"

        return f"cooc_{self.scaler.spec.tag}_g{join(self.glcm_mm)}_l{join(self.lbp_mm)}_q{self.levels}"

    @property
    def width(self) -> int:
        """Length of the feature vector."""
        return 4 * len(self.glcm_mm) + LBP_BINS * len(self.lbp_mm)

    def extract(self, photo: Photo) -> FloatArray:
        """Feature vector of one photo (length :attr:`width`)."""
        grey = standardised_grey(self.scaler.load(photo))
        ppm = self.scaler.spec.target_ppm
        parts: list[FloatArray] = []
        if self.glcm_mm:
            levels_img = quantise(grey, self.levels)
            for distance in self.glcm_mm:
                offsets = direction_offsets(round(distance * ppm))
                parts.append(np.mean([glcm_stats(glcm(levels_img, o, self.levels)) for o in offsets], axis=0))
        parts.extend(lbp_histogram(grey, r * ppm) for r in self.lbp_mm)
        return np.concatenate(parts)
