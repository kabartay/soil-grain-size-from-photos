"""Hand-made texture features measured in physical units (millimetres), so they mean the same on every camera.

All scales are given in millimetres and converted with the common pixels-per-millimetre of
:class:`~soilgsd.adapters.images.ScaleSpec`. Grey levels are standardised per photo (zero mean, unit
standard deviation) before any measurement, so exposure and white balance do not enter; colour is opt-in
because it transfers badly between phones (public notebook evidence, docs/DESIGN.md).
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage

from soilgsd.adapters.images import ScaleSpec, scaled_photo
from soilgsd.domain.samples import Photo

_EPS = 1e-6


def _grey(rgb: np.ndarray) -> np.ndarray:
    """Rec. 601 luma, standardised to zero mean and unit variance."""
    grey = rgb.astype(np.float32) @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    return (grey - grey.mean()) / (grey.std() + _EPS)


def dog_energies(grey: np.ndarray, sigmas_px: list[float]) -> np.ndarray:
    """Log standard deviation of each difference-of-Gaussians band between consecutive scales."""
    blurred = [grey] + [ndimage.gaussian_filter(grey, s) for s in sigmas_px]
    return np.log(np.array([np.std(a - b) for a, b in itertools.pairwise(blurred)]) + _EPS)


def local_std(grey: np.ndarray, windows_px: list[int]) -> np.ndarray:
    """Log of the mean local standard deviation in square windows."""
    out = []
    for w in windows_px:
        w = max(2, int(w))
        mean = ndimage.uniform_filter(grey, w)
        sq = ndimage.uniform_filter(grey * grey, w)
        out.append(np.mean(np.sqrt(np.clip(sq - mean * mean, 0, None))))
    return np.log(np.array(out) + _EPS)


def gradient_energy(grey: np.ndarray, sigmas_px: list[float]) -> np.ndarray:
    """Log mean Gaussian gradient magnitude at each scale, multiplied by the scale (scale-normalised)."""
    return np.log(np.array([s * ndimage.gaussian_gradient_magnitude(grey, s).mean() for s in sigmas_px]) + _EPS)


def spectrum_bands(grey: np.ndarray, ppm: float, edges_cpmm: list[float]) -> np.ndarray:
    """Log fraction of spectral power (Hann-windowed) in radial bands given in cycles per millimetre."""
    h, w = grey.shape
    window = np.outer(np.hanning(h), np.hanning(w)).astype(np.float32)
    power = np.abs(np.fft.rfft2(grey * window)) ** 2
    fy = np.fft.fftfreq(h)[:, None] * ppm
    fx = np.fft.rfftfreq(w)[None, :] * ppm
    radius = np.sqrt(fx * fx + fy * fy)
    total = power[radius > 0].sum() + _EPS
    return np.log(
        np.array([power[(radius >= lo) & (radius < hi)].sum() / total for lo, hi in itertools.pairwise(edges_cpmm)])
        + _EPS
    )  # fmt: skip


def grey_shape(grey: np.ndarray) -> np.ndarray:
    """Skewness, kurtosis and the dark/bright tails of the standardised grey histogram (shadows, highlights)."""
    flat = grey.ravel()
    return np.array([
        np.mean(flat**3), np.log(np.mean(flat**4)), np.mean(flat < -1.5), np.mean(flat > 1.5),
    ])  # fmt: skip


def colour(rgb: np.ndarray) -> np.ndarray:
    """Chromaticity means and spread (r/(r+g+b), g/(r+g+b)); camera-sensitive."""
    x = rgb.reshape(-1, 3).astype(np.float32) + 1.0
    chroma = x[:, :2] / x.sum(axis=1, keepdims=True)
    return np.concatenate([chroma.mean(axis=0), chroma.std(axis=0)])


@dataclass(frozen=True)
class TextureFeatures:
    """:class:`~soilgsd.application.ports.FeatureExtractor` of multi-scale texture statistics.

    Attributes:
        spec: common scale and crop.
        scales_mm: Gaussian scales for DoG bands and gradients.
        windows_mm: local-std window sizes.
        spectrum_cpmm: radial band edges, cycles per millimetre (upper edge at most ppm / 2).
        with_colour: append chromaticity features.
    """

    spec: ScaleSpec = field(default_factory=ScaleSpec)
    scales_mm: tuple[float, ...] = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0)
    windows_mm: tuple[float, ...] = (1.0, 2.0, 4.0, 8.0, 16.0, 32.0)
    spectrum_cpmm: tuple[float, ...] = (0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.25)
    with_colour: bool = False

    @property
    def name(self) -> str:
        """Cache key."""
        return (
            f"texture_{self.spec.tag}_s{'-'.join(f'{s:g}' for s in self.scales_mm)}"
            f"_w{'-'.join(f'{s:g}' for s in self.windows_mm)}_c{int(self.with_colour)}"
        )

    def extract(self, photo: Photo) -> np.ndarray:
        """Feature vector of one photo."""
        rgb = scaled_photo(photo, self.spec)
        grey = _grey(rgb)
        ppm = self.spec.target_ppm
        parts = [
            dog_energies(grey, [s * ppm for s in self.scales_mm]),
            local_std(grey, [round(w * ppm) for w in self.windows_mm]),
            gradient_energy(grey, [s * ppm for s in self.scales_mm[1:]]),
            spectrum_bands(grey, ppm, list(self.spectrum_cpmm)),
            grey_shape(grey),
        ]
        if self.with_colour:
            parts.append(colour(rgb))
        return np.concatenate(parts).astype(np.float64)
