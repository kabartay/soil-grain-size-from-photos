"""Photos, cameras, samples and site groups: naming rules measured on the competition files.

Measured facts (docs/DATA.md):

- Training photos are named ``<Camera>_<sample_id>_<nn>.jpg`` (``Motorola_Edge_F827_01.jpg``); test photos
  ``<Camera>_<sample_id> (<n>).JPG`` (``iPhone16_HPC_Airbus BS6-3 (2).JPG``), once without the index.
- Test file names spell Muenster with an umlaut and a comma (``Münster_BS6_9,0-10m``), and unzip may mangle
  the umlaut; ``sample_submission.csv`` spells it ``Muenster_BS6_9_0-10m``. :func:`normalise_key` folds both.
- The host downsampled the training photos (Motorola Edge 4000 -> 1600 px, Samsung A52 9248 -> 1599 px)
  without changing ``ppm.csv``; :meth:`Camera.effective_ppm` rescales by the actual image size.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_UMLAUTS = (("ü", "ue"), ("Ã¼", "ue"), ("++", "ue"), ("ö", "oe"), ("ä", "ae"), ("ß", "ss"))


def normalise_key(text: str) -> str:
    """Fold a sample name to a comparison key: umlauts spelled out, lower case, alphanumerics only."""
    for src, dst in _UMLAUTS:
        text = text.replace(src, dst)
    return re.sub(r"[^0-9a-z]", "", text.lower())


@dataclass(frozen=True)
class Camera:
    """One phone model from ``ppm.csv``: native sensor size and pixels per millimetre at 21 cm."""

    name: str
    native_width: int
    native_height: int
    ppm: float

    @property
    def key(self) -> str:
        """Normalised name used to match file-name prefixes (``iphone16``, ``motorolaedge60fusion``)."""
        return normalise_key(self.name)

    def effective_ppm(self, width: int, height: int) -> float:
        """Pixels per millimetre of a photo of this camera stored at ``width`` x ``height`` pixels.

        Uses the long side, so EXIF rotation does not matter.
        """
        return self.ppm * max(width, height) / max(self.native_width, self.native_height)


@dataclass(frozen=True)
class Photo:
    """One photograph: where it is, which camera took it and which sample it shows."""

    path: str
    camera: Camera
    sample_id: str


def match_camera(file_name: str, cameras: list[Camera]) -> Camera:
    """The camera whose normalised name is the longest prefix of the normalised file name."""
    key = normalise_key(file_name)
    hits = [c for c in cameras if key.startswith(c.key)]
    if not hits:
        raise ValueError(f"no camera matches {file_name!r}")
    return max(hits, key=lambda c: len(c.key))


def photo_stem(file_name: str, camera: Camera) -> str:
    """Normalised sample part of a file name: camera prefix, extension and photo index removed."""
    stem = re.sub(r"\.(jpe?g)$", "", file_name, flags=re.IGNORECASE)
    stem = re.sub(r"(\s*\(\d+\)|_\d{2})$", "", stem)
    return normalise_key(stem)[len(camera.key) :]


def match_sample(file_name: str, camera: Camera, sample_ids: list[str]) -> str:
    """The sample id a photo belongs to (exact match of normalised keys, else a unique longest suffix match)."""
    stem = photo_stem(file_name, camera)
    keys = {normalise_key(s): s for s in sample_ids}
    if stem in keys:
        return keys[stem]
    hits = [s for k, s in keys.items() if stem.endswith(k)]
    if len(hits) != 1:
        raise ValueError(f"{file_name!r} matches {hits}")
    return hits[0]


def site_groups(sample_ids: list[str], max_gap: int = 12) -> dict[str, int]:
    """Group laboratory ids that probably come from one site, for grouped cross-validation.

    Ids share a group when they have the same letter prefix and consecutive numbers differ by at most
    ``max_gap`` (H366, H367, ..., H374 is one site; H637 is not H617's). With the default this gives the
    13 groups used by the strongest public notebook. Ids without the letter+digits shape form their own group.
    """
    parsed = []
    for sid in sample_ids:
        m = re.fullmatch(r"([A-Za-z]+)(\d+)", sid)
        parsed.append((m.group(1), int(m.group(2)), sid) if m else (sid, 0, sid))
    groups: dict[str, int] = {}
    group = -1
    last: tuple[str, int] | None = None
    for letter, number, sid in sorted(parsed):
        if last is None or letter != last[0] or number - last[1] > max_gap or not re.fullmatch(r"[A-Za-z]+\d+", sid):
            group += 1
        groups[sid] = group
        last = (letter, number)
    return groups
