"""Photo loading at a common physical scale.

Every photo is EXIF-rotated, reduced to its first frame (some iPhone files are MPO), cropped to the centre
(the tray frame and the lamp sit at the edges) and resampled with area averaging to ``target_ppm`` pixels per
millimetre. Training photos are already at about 4.55-4.60 px/mm, so the default 4.5 keeps them nearly
untouched and brings the native-resolution test photos (14-20 px/mm) down to the training scale.

Photos stored above the target scale can also be re-encoded as JPEG (``degrade_quality``), mimicking the
host's downsample-and-save of the training photos. Results are cached as PNG under ``data/cache/scaled``.
"""

from __future__ import annotations

import hashlib
import io
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from soilgsd.domain.samples import Photo

CACHE_ROOT = Path(os.environ.get("SOILGSD_CACHE", "data/cache"))


@dataclass(frozen=True)
class ScaleSpec:
    """How a photo is brought to the common scale.

    Attributes:
        target_ppm: output pixels per millimetre.
        crop: kept fraction of each side, centred (0.6 keeps the middle 60% x 60%).
        degrade_quality: JPEG quality applied after downsampling photos that were above the target scale
            (0 disables it).
    """

    target_ppm: float = 4.5
    crop: float = 0.6
    degrade_quality: int = 0

    @property
    def tag(self) -> str:
        """Cache-directory name."""
        return f"ppm{self.target_ppm:g}_crop{self.crop:g}_q{self.degrade_quality}"


def open_photo(path: str) -> Image.Image:
    """First frame of a photo, EXIF-rotated, as RGB."""
    with Image.open(path) as image:
        image.seek(0)
        return ImageOps.exif_transpose(image).convert("RGB")


def scaled_photo(photo: Photo, spec: ScaleSpec, cache: Path | None = None) -> np.ndarray:
    """RGB uint8 array of the photo's centre at ``spec.target_ppm`` (cached under ``cache``, default CACHE_ROOT)."""
    cache = CACHE_ROOT if cache is None else cache
    key = hashlib.sha1(photo.path.encode()).hexdigest()[:16]
    target = cache / "scaled" / spec.tag / f"{key}.png"
    if target.exists():
        return np.asarray(Image.open(target).convert("RGB"))
    image = open_photo(photo.path)
    width, height = image.size
    ppm = photo.camera.effective_ppm(width, height)
    keep_w, keep_h = round(width * spec.crop), round(height * spec.crop)
    left, top = (width - keep_w) // 2, (height - keep_h) // 2
    image = image.crop((left, top, left + keep_w, top + keep_h))
    factor = spec.target_ppm / ppm
    size = (max(1, round(keep_w * factor)), max(1, round(keep_h * factor)))
    image = image.resize(size, Image.Resampling.BOX if factor < 1 else Image.Resampling.BICUBIC)
    if spec.degrade_quality and factor < 0.9:
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=spec.degrade_quality)
        image = Image.open(io.BytesIO(buffer.getvalue())).convert("RGB")
    target.parent.mkdir(parents=True, exist_ok=True)
    image.save(target)
    return np.asarray(image)
