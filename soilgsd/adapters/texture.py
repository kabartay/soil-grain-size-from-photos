"""Hand-made texture features measured in physical units (millimetres), so they mean the same on every camera.

Scales are given in millimetres and converted with the common pixels per millimetre of the
:class:`~soilgsd.adapters.images.PhotoScaler`. Grey levels are standardised per photo (zero mean, unit standard
deviation) before any measurement, so exposure and white balance do not enter. Colour is opt-in because it transfers
badly between phones (public-notebook evidence, docs/DESIGN.md).

Feature groups, in vector order:

==================  ======================================================================  ======
group               meaning                                                                 length
==================  ======================================================================  ======
DoG bands           log std of each difference-of-Gaussians band between consecutive scales  n_s
local std           log mean local standard deviation per window                            n_w
gradients           log scale-normalised mean gradient magnitude, scales 2..n_s              n_s - 1
spectrum            log share of Hann-windowed power per radial band (cycles/mm)             n_b - 1
grey shape          skewness, log kurtosis, dark tail, bright tail                           4
colour (optional)   chromaticity mean and spread                                            4
==================  ======================================================================  ======
"""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray
from scipy import ndimage

from soilgsd.adapters.images import PhotoScaler, RgbArray
from soilgsd.application.ports import FloatArray
from soilgsd.domain.errors import ConfigurationError
from soilgsd.domain.samples import Photo

_EPS = 1e-6
GROUPS = ("dog", "std", "grad", "spectrum", "shape")
"""Feature groups in vector order (see the module table); ``TextureFeatures.groups`` selects a subset."""
_LUMA = np.array([0.299, 0.587, 0.114], dtype=np.float32)

GreyArray = NDArray[np.float32]
"""Standardised grey image."""


def standardised_grey(rgb: RgbArray) -> GreyArray:
    """Rec. 601 luma, standardised to zero mean and unit variance."""
    grey: GreyArray = rgb.astype(np.float32) @ _LUMA
    out: GreyArray = (grey - grey.mean()) / (grey.std() + _EPS)
    return out


def dog_energies(grey: GreyArray, sigmas_px: Sequence[float]) -> FloatArray:
    """Log standard deviation of each difference-of-Gaussians band between consecutive scales (first: the image)."""
    blurred = [grey, *(ndimage.gaussian_filter(grey, s) for s in sigmas_px)]
    return np.log(np.array([np.std(a - b) for a, b in itertools.pairwise(blurred)], dtype=np.float64) + _EPS)


def local_std(grey: GreyArray, windows_px: Sequence[int]) -> FloatArray:
    """Log of the mean local standard deviation in square windows (at least 2 px)."""
    out = []
    for size in windows_px:
        size = max(2, int(size))
        mean = ndimage.uniform_filter(grey, size)
        mean_sq = ndimage.uniform_filter(grey * grey, size)
        out.append(np.mean(np.sqrt(np.clip(mean_sq - mean * mean, 0, None))))
    return np.log(np.array(out, dtype=np.float64) + _EPS)


def gradient_energy(grey: GreyArray, sigmas_px: Sequence[float]) -> FloatArray:
    """Log mean Gaussian gradient magnitude at each scale, multiplied by the scale (scale-normalised)."""
    return np.log(
        np.array([s * ndimage.gaussian_gradient_magnitude(grey, s).mean() for s in sigmas_px], dtype=np.float64) + _EPS
    )


def spectrum_bands(grey: GreyArray, ppm: float, edges_cpmm: Sequence[float]) -> FloatArray:
    """Log share of spectral power (Hann-windowed) in radial bands whose edges are given in cycles per millimetre."""
    h, w = grey.shape
    window = np.outer(np.hanning(h), np.hanning(w)).astype(np.float32)
    power = np.abs(np.fft.rfft2(grey * window)) ** 2
    radius = np.hypot(np.fft.rfftfreq(w)[None, :] * ppm, np.fft.fftfreq(h)[:, None] * ppm)
    total = power[radius > 0].sum() + _EPS
    shares = [power[(radius >= lo) & (radius < hi)].sum() / total for lo, hi in itertools.pairwise(edges_cpmm)]
    return np.log(np.array(shares, dtype=np.float64) + _EPS)


def grey_shape(grey: GreyArray) -> FloatArray:
    """Skewness, log kurtosis and the dark/bright tails (beyond 1.5 sd) of the standardised grey histogram."""
    flat = grey.ravel()
    return np.array(
        [np.mean(flat**3), np.log(np.mean(flat**4)), np.mean(flat < -1.5), np.mean(flat > 1.5)], dtype=np.float64
    )


def chromaticity(rgb: RgbArray) -> FloatArray:
    """Mean and spread of r/(r+g+b) and g/(r+g+b); camera-sensitive."""
    x = rgb.reshape(-1, 3).astype(np.float32) + 1.0
    chroma = x[:, :2] / x.sum(axis=1, keepdims=True)
    return np.concatenate([chroma.mean(axis=0), chroma.std(axis=0)]).astype(np.float64)


@dataclass(frozen=True)
class TextureFeatures:
    """:class:`~soilgsd.application.ports.FeatureExtractor` of multi-scale texture statistics in millimetres.

    Attributes:
        scaler: common scale, crop and cache of the input photos.
        scales_mm: Gaussian scales for DoG bands and gradients (increasing).
        windows_mm: local-std window sizes.
        spectrum_cpmm: radial band edges in cycles per millimetre (increasing, at most the Nyquist ppm / 2).
        with_colour: append chromaticity features.
        groups: feature groups to compute, a subset of :data:`GROUPS` kept in :data:`GROUPS` order.

    Raises:
        ConfigurationError: empty or non-increasing scales or band edges, edges above the Nyquist frequency, or
            unknown or empty groups.
    """

    scaler: PhotoScaler = field(default_factory=PhotoScaler)
    scales_mm: tuple[float, ...] = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0)
    windows_mm: tuple[float, ...] = (1.0, 2.0, 4.0, 8.0, 16.0, 32.0)
    spectrum_cpmm: tuple[float, ...] = (0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.25)
    with_colour: bool = False
    groups: tuple[str, ...] = GROUPS

    def __post_init__(self) -> None:
        if not self.groups or set(self.groups) - set(GROUPS):
            raise ConfigurationError(f"groups must be a non-empty subset of {GROUPS}, got {self.groups}")
        object.__setattr__(self, "groups", tuple(g for g in GROUPS if g in self.groups))
        for label, values in (("scales_mm", self.scales_mm), ("spectrum_cpmm", self.spectrum_cpmm)):
            if len(values) < 2 or any(b <= a for a, b in itertools.pairwise(values)) or values[0] <= 0:
                raise ConfigurationError(f"{label} must be at least two increasing positive values, got {values}")
        if not self.windows_mm or min(self.windows_mm) <= 0:
            raise ConfigurationError(f"windows_mm must be positive, got {self.windows_mm}")
        nyquist = self.scaler.spec.target_ppm / 2
        if self.spectrum_cpmm[-1] > nyquist + 1e-9:
            raise ConfigurationError(f"spectrum edge {self.spectrum_cpmm[-1]} above Nyquist {nyquist} cycles/mm")

    @property
    def name(self) -> str:
        """Cache key covering every parameter."""

        def join(values: Sequence[float]) -> str:
            return "-".join(f"{v:g}" for v in values)

        return (
            f"texture_{self.scaler.spec.tag}_s{join(self.scales_mm)}_w{join(self.windows_mm)}"
            f"_f{join(self.spectrum_cpmm)}_c{int(self.with_colour)}"
            + ("" if self.groups == GROUPS else "_g" + "-".join(self.groups))
        )

    @property
    def width(self) -> int:
        """Length of the feature vector."""
        n_s, n_w, n_b = len(self.scales_mm), len(self.windows_mm), len(self.spectrum_cpmm)
        sizes = {"dog": n_s, "std": n_w, "grad": n_s - 1, "spectrum": n_b - 1, "shape": 4}
        return sum(sizes[g] for g in self.groups) + (4 if self.with_colour else 0)

    def extract(self, photo: Photo) -> FloatArray:
        """Feature vector of one photo (length :attr:`width`)."""
        rgb = self.scaler.load(photo)
        grey = standardised_grey(rgb)
        ppm = self.scaler.spec.target_ppm
        compute = {
            "dog": lambda: dog_energies(grey, [s * ppm for s in self.scales_mm]),
            "std": lambda: local_std(grey, [round(w * ppm) for w in self.windows_mm]),
            "grad": lambda: gradient_energy(grey, [s * ppm for s in self.scales_mm[1:]]),
            "spectrum": lambda: spectrum_bands(grey, ppm, self.spectrum_cpmm),
            "shape": lambda: grey_shape(grey),
        }
        parts = [compute[g]() for g in self.groups]
        if self.with_colour:
            parts.append(chromaticity(rgb))
        return np.concatenate(parts)
