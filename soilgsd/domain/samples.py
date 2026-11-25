"""Photos, cameras, samples and site groups: naming rules measured on the competition files.

Measured facts (docs/DATA.md):

- Training photos are named ``<Camera>_<sample_id>_<nn>.jpg`` (``Motorola_Edge_F827_01.jpg``); test photos
  ``<Camera>_<sample_id> (<n>).JPG`` (``iPhone16_HPC_Airbus BS6-3 (2).JPG``), once without the index.
- Test file names spell Muenster with an umlaut and a comma (``Münster_BS6_9,0-10m``) and unzip may mangle the
  umlaut; ``sample_submission.csv`` spells it ``Muenster_BS6_9_0-10m``. :func:`normalise_key` folds all of them.
- The host downsampled the training photos (Motorola Edge 4000 -> 1600 px, Samsung A52 9248 -> 1599 px) without
  changing ``ppm.csv``; :meth:`Camera.effective_ppm` rescales by the stored image size.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Final

from soilgsd.domain.errors import ConfigurationError, DataError

_FOLDS: Final[tuple[tuple[str, str], ...]] = (
    ("ü", "ue"), ("Ã¼", "ue"), ("++", "ue"), ("ö", "oe"), ("ä", "ae"), ("ß", "ss"),
)  # fmt: skip
"""Spellings folded before comparing names, including the ``M++nster`` produced by some unzip tools."""

_LAB_ID: Final[re.Pattern[str]] = re.compile(r"([A-Za-z]+)(\d+)")
_PHOTO_SUFFIX: Final[re.Pattern[str]] = re.compile(r"\.(jpe?g)$", re.IGNORECASE)
_PHOTO_INDEX: Final[re.Pattern[str]] = re.compile(r"(\s*\(\d+\)|_\d{2})$")


def normalise_key(text: str) -> str:
    """Fold a name to a comparison key: umlauts spelled out, lower case, alphanumerics only."""
    for src, dst in _FOLDS:
        text = text.replace(src, dst)
    return re.sub(r"[^0-9a-z]", "", text.lower())


@dataclass(frozen=True)
class Camera:
    """One phone model from ``ppm.csv``: native sensor size and pixels per millimetre at the 21 cm working distance.

    Attributes:
        name: phone name as in the ``phone`` column (``"Samsung A52"``).
        native_width: full-resolution width in pixels.
        native_height: full-resolution height in pixels.
        ppm: pixels per millimetre at full resolution.
    """

    name: str
    native_width: int
    native_height: int
    ppm: float

    def __post_init__(self) -> None:
        if not self.name or self.native_width <= 0 or self.native_height <= 0 or not self.ppm > 0:
            raise DataError(f"invalid camera record {self!r}")

    @property
    def key(self) -> str:
        """Normalised name used to match file-name prefixes (``iphone16``, ``motorolaedge60fusion``)."""
        return normalise_key(self.name)

    def effective_ppm(self, width: int, height: int) -> float:
        """Pixels per millimetre of a photo of this camera stored at ``width`` x ``height`` pixels.

        Uses the long side, so EXIF rotation does not matter.

        Raises:
            ConfigurationError: a non-positive size.
        """
        if width <= 0 or height <= 0:
            raise ConfigurationError(f"image size must be positive, got {width} x {height}")
        return self.ppm * max(width, height) / max(self.native_width, self.native_height)


@dataclass(frozen=True)
class Photo:
    """One photograph: where it is, which camera took it and which sample it shows."""

    path: str
    camera: Camera
    sample_id: str


def match_camera(file_name: str, cameras: Iterable[Camera]) -> Camera:
    """The camera whose normalised name is the longest prefix of the normalised file name.

    Raises:
        DataError: no camera matches.
    """
    key = normalise_key(file_name)
    hits = [c for c in cameras if key.startswith(c.key)]
    if not hits:
        raise DataError(f"no camera matches photo {file_name!r}")
    return max(hits, key=lambda c: len(c.key))


def photo_stem(file_name: str, camera: Camera) -> str:
    """Normalised sample part of a file name: camera prefix, extension and photo index removed."""
    stem = _PHOTO_INDEX.sub("", _PHOTO_SUFFIX.sub("", file_name))
    return normalise_key(stem).removeprefix(camera.key)


def match_sample(file_name: str, camera: Camera, sample_ids: Sequence[str]) -> str:
    """The sample id a photo belongs to: exact match of normalised keys, else the unique id the stem ends with.

    Raises:
        DataError: no id or more than one id matches.
    """
    stem = photo_stem(file_name, camera)
    keys = {normalise_key(s): s for s in sample_ids}
    if stem in keys:
        return keys[stem]
    hits = [s for k, s in keys.items() if stem.endswith(k)]
    if len(hits) != 1:
        raise DataError(f"photo {file_name!r} matches {len(hits)} sample ids {hits}; expected exactly one")
    return hits[0]


def site_groups(sample_ids: Sequence[str], max_gap: int = 12) -> dict[str, int]:
    """Group laboratory ids that probably come from one site, for grouped cross-validation.

    Ids share a group when they have the same letter prefix and consecutive numbers differ by at most ``max_gap``
    (H366, H367, ..., H374 form one site; H637 is not H617's). The default gives the 13 groups of docs/DATA.md.
    An id without the letters-then-digits shape forms a group of its own. Group numbers follow sorted id order.

    Raises:
        ConfigurationError: ``max_gap`` is negative or the ids are not unique.
    """
    if max_gap < 0:
        raise ConfigurationError(f"max_gap must be >= 0, got {max_gap}")
    if len(set(sample_ids)) != len(sample_ids):
        raise ConfigurationError("sample ids must be unique")
    lab: list[tuple[str, int, str]] = []
    other: list[str] = []
    for sid in sample_ids:
        match = _LAB_ID.fullmatch(sid)
        if match:
            lab.append((match.group(1), int(match.group(2)), sid))
        else:
            other.append(sid)
    groups: dict[str, int] = {}
    group = -1
    previous: tuple[str, int] | None = None
    for letter, number, sid in sorted(lab):
        if previous is None or letter != previous[0] or number - previous[1] > max_gap:
            group += 1
        groups[sid] = group
        previous = (letter, number)
    for sid in sorted(other):
        group += 1
        groups[sid] = group
    return groups
