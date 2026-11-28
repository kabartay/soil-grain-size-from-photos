"""Fine-tuned CNN on the common-scale photos: site- and camera-grouped cross-validation and test predictions.

The last untried model family (docs/DESIGN.md, 2026-11-28). It reuses the package for everything except the network:
photos are loaded by :class:`~soilgsd.adapters.images.PhotoScaler` (4.5 px/mm, centre 60%), folds come from
:func:`~soilgsd.application.validation.folds`, the camera scheme follows
:func:`~soilgsd.application.validation.cross_validate` (train on the other cameras' photos, predict one camera's), and
results are written as a run record in the ``runs/`` format, so ``soilgsd compare`` and ``blend-runs`` work on it
unchanged. The configuration is fixed before any score is seen: no early stopping and no epoch picked on a
validation fold.

Network: an ImageNet-pretrained backbone embeds square views of each photo; a soil's embedding is the mean over all
its views and photos; a small head outputs 11 softmax increments whose cumulative sum is the curve (valid by
construction). Loss: the competition metric (log-width-weighted absolute error over the first ten points). Training:
head only with the backbone frozen, then the last backbone stages at a lower rate; batch-norm statistics stay frozen.
Input: the standardised grey image in all three channels (default; colour transfers badly between phones) or
per-channel standardised RGB.

Runs on a Kaggle GPU (``scripts/cnn/kaggle/``) or, with ``--smoke``, on a laptop CPU in a few minutes. Outputs in
``--out``: ``<name>.json`` (run record) and ``<name>_test.csv`` (test predictions as a checked submission file).

Usage:
    python scripts/cnn/train_cnn.py --data data/raw --out runs --arch mobilenet_v3_small --channels grey
"""

from __future__ import annotations

import sys
from pathlib import Path


def _bootstrap() -> None:
    """Make ``soilgsd`` importable on Kaggle (zipped package in an attached dataset) and from a source checkout."""
    here = Path(__file__).resolve()
    candidates = [here.parents[2]]
    kaggle_input = Path("/kaggle/input")
    if kaggle_input.exists():
        candidates += [p for p in kaggle_input.rglob("soilgsd.zip")]
        candidates += [p.parent.parent for p in kaggle_input.rglob("soilgsd/__init__.py")]
    for path in candidates:
        if path.suffix == ".zip" or (path / "soilgsd" / "__init__.py").exists():
            sys.path.insert(0, str(path))
            return


_bootstrap()

import argparse  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from dataclasses import asdict, dataclass, field  # noqa: E402
from datetime import UTC, datetime  # noqa: E402
from enum import StrEnum  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402
from torchvision import models  # noqa: E402

from soilgsd.adapters.files import KaggleFiles  # noqa: E402
from soilgsd.adapters.images import PhotoScaler  # noqa: E402
from soilgsd.adapters.submission import check_submission, write_submission  # noqa: E402
from soilgsd.application.ports import Dataset  # noqa: E402
from soilgsd.application.validation import ALL_CAMERAS, Scheme, Scored, UnitScore, folds  # noqa: E402
from soilgsd.domain.errors import ConfigurationError, DataError  # noqa: E402
from soilgsd.domain.grid import LOG_WIDTHS, repair  # noqa: E402
from soilgsd.domain.metric import emd  # noqa: E402
from soilgsd.domain.samples import Photo  # noqa: E402


class Arch(StrEnum):
    """Pretrained backbones (torchvision, ImageNet-1k weights)."""

    MOBILENET = "mobilenet_v3_small"
    CONVNEXT = "convnext_tiny"


class Channels(StrEnum):
    """What the network sees."""

    GREY = "grey"
    RGB = "rgb"


@dataclass(frozen=True)
class CnnConfig:
    """Every training choice; fixed before any cross-validation score is seen.

    Attributes:
        arch: backbone.
        channels: grey (standardised luma in all channels) or per-channel standardised RGB.
        view_px: side of a square view at 4.5 px/mm (256 px = 57 mm).
        photos_per_soil: photos drawn per soil per step (all when fewer).
        views_per_photo: random views per drawn photo while training.
        batch_soils: soils per optimiser step.
        repeats: passes over the training soils per epoch.
        warm_epochs: epochs training the head with the backbone frozen.
        tune_epochs: epochs also training the last ``tune_stages`` backbone stages.
        tune_stages: number of trailing backbone stages unfrozen in the second phase.
        lr_head, lr_tune_head, lr_backbone: learning rates (AdamW).
        weight_decay: AdamW weight decay.
        hidden: width of the head's hidden layer.
        dropout: dropout before the head's output layer.
        seeds: one model per seed; predictions are averaged.
        max_tiles: deterministic views per photo at inference (a grid), each in 4 rotations.
    """

    arch: Arch = Arch.MOBILENET
    channels: Channels = Channels.GREY
    view_px: int = 256
    photos_per_soil: int = 4
    views_per_photo: int = 2
    batch_soils: int = 4
    repeats: int = 4
    warm_epochs: int = 10
    tune_epochs: int = 10
    tune_stages: int = 3
    lr_head: float = 1e-3
    lr_tune_head: float = 3e-4
    lr_backbone: float = 3e-5
    weight_decay: float = 1e-4
    hidden: int = 128
    dropout: float = 0.2
    seeds: tuple[int, ...] = (0,)
    max_tiles: int = 6

    @property
    def tag(self) -> str:
        """Short run name."""
        return f"cnn_{'mnv3' if self.arch is Arch.MOBILENET else 'cnxt'}_{self.channels}"


# ---------------------------------------------------------------------------------------------------- images


def photo_tensor(rgb: np.ndarray, channels: Channels) -> torch.Tensor:
    """(3, H, W) float tensor: standardised luma repeated, or each RGB channel standardised on its own."""
    x = rgb.astype(np.float32)
    if channels is Channels.GREY:
        grey = x @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
        grey = (grey - grey.mean()) / (grey.std() + 1e-6)
        out = np.repeat(grey[None], 3, axis=0)
    else:
        chw = x.transpose(2, 0, 1)
        mean = chw.mean(axis=(1, 2), keepdims=True)
        std = chw.std(axis=(1, 2), keepdims=True)
        out = (chw - mean) / (std + 1e-6)
    return torch.from_numpy(np.ascontiguousarray(out))


def random_views(img: torch.Tensor, n: int, px: int, gen: torch.Generator) -> torch.Tensor:
    """``n`` random square crops with a random rotation by 90 degrees and flip (exact invariances of a soil photo).

    Raises:
        DataError: the photo is smaller than a view.
    """
    _, h, w = img.shape
    if h < px or w < px:
        raise DataError(f"photo of {h}x{w} px is smaller than a {px} px view")
    out = []
    for _ in range(n):
        top = int(torch.randint(0, h - px + 1, (1,), generator=gen))
        left = int(torch.randint(0, w - px + 1, (1,), generator=gen))
        view = img[:, top : top + px, left : left + px]
        view = torch.rot90(view, int(torch.randint(0, 4, (1,), generator=gen)), dims=(1, 2))
        if int(torch.randint(0, 2, (1,), generator=gen)):
            view = torch.flip(view, dims=(2,))
        out.append(view)
    return torch.stack(out)


def grid_views(img: torch.Tensor, px: int, max_tiles: int) -> torch.Tensor:
    """Deterministic views: an evenly spaced grid of up to ``max_tiles`` crops, each in 4 rotations."""
    _, h, w = img.shape
    rows = max(1, min(h // px, 2))
    cols = max(1, min(max_tiles // rows, w // px))
    tops = np.linspace(0, h - px, rows).round().astype(int)
    lefts = np.linspace(0, w - px, cols).round().astype(int)
    tiles = [img[:, t : t + px, left : left + px] for t in tops for left in lefts]
    return torch.stack([torch.rot90(t, k, dims=(1, 2)) for t in tiles for k in range(4)])


# ---------------------------------------------------------------------------------------------------- network


class BagNet(nn.Module):
    """Pretrained backbone, mean embedding per soil, softmax-increment head (monotone curve in [0, 100])."""

    def __init__(self, config: CnnConfig, pretrained: bool = True) -> None:
        super().__init__()
        if config.arch is Arch.MOBILENET:
            base = models.mobilenet_v3_small(weights="IMAGENET1K_V1" if pretrained else None)
            self.backbone: nn.Sequential = base.features
            dim = 576
        else:
            cnx = models.convnext_tiny(weights="IMAGENET1K_V1" if pretrained else None)
            self.backbone = cnx.features
            dim = 768
        self.stages = list(self.backbone.children())
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, config.hidden),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.hidden, 11),
        )

    def embed(self, views: torch.Tensor) -> torch.Tensor:
        """(n, dim) embeddings of (n, 3, px, px) views."""
        out: torch.Tensor = self.pool(self.backbone(views)).flatten(1)
        return out

    def curve(self, soil_embeddings: torch.Tensor) -> torch.Tensor:
        """(b, 11) percent passing from (b, dim) soil embeddings."""
        increments = torch.softmax(self.head(soil_embeddings.float()), dim=1) * 100.0
        return torch.cumsum(increments, dim=1)

    def set_trainable(self, stages: int) -> None:
        """Freeze the backbone except its last ``stages`` stages (0 = head only). Batch-norm stays in eval mode."""
        for p in self.backbone.parameters():
            p.requires_grad = False
        for stage in self.stages[len(self.stages) - stages :] if stages else []:
            for p in stage.parameters():
                p.requires_grad = True

    def train(self, mode: bool = True) -> BagNet:
        """Train mode for the head only; the backbone keeps its ImageNet batch-norm statistics."""
        super().train(mode)
        self.backbone.eval()
        return self


def metric_loss(pred: torch.Tensor, target: torch.Tensor, widths: torch.Tensor) -> torch.Tensor:
    """Mean competition EMD of a batch (first ten points, log-width weights)."""
    return (torch.abs(pred[:, :10] - target[:, :10]) * widths).sum(dim=1).mean()


# ---------------------------------------------------------------------------------------------------- fit/predict


@dataclass
class Trainer:
    """Fits and applies :class:`BagNet` models on in-memory photo tensors.

    Attributes:
        config: training choices.
        images: photo path -> (3, H, W) tensor at the common scale.
        device: torch device.
        pretrained: load ImageNet weights (off only in tests).
    """

    config: CnnConfig
    images: dict[str, torch.Tensor]
    device: torch.device
    pretrained: bool = True
    widths: torch.Tensor = field(init=False)

    def __post_init__(self) -> None:
        self.widths = torch.tensor(LOG_WIDTHS, dtype=torch.float32, device=self.device)

    def _autocast(self) -> torch.autocast:
        return torch.autocast(device_type=self.device.type, dtype=torch.float16, enabled=self.device.type == "cuda")

    def fit(self, bags: dict[str, list[Photo]], curves: dict[str, np.ndarray], seed: int) -> BagNet:
        """One model on the soils of ``bags`` (soil id -> photos used for training).

        Raises:
            ConfigurationError: fewer than two training soils.
        """
        cfg = self.config
        soils = sorted(s for s, ps in bags.items() if ps)
        if len(soils) < 2:
            raise ConfigurationError(f"need at least two training soils, got {len(soils)}")
        torch.manual_seed(seed)
        gen = torch.Generator().manual_seed(seed)
        model = BagNet(cfg, self.pretrained).to(self.device)
        scaler = torch.amp.GradScaler(enabled=self.device.type == "cuda")
        phases = [
            (0, cfg.warm_epochs, cfg.lr_head, 0.0),
            (cfg.tune_stages, cfg.tune_epochs, cfg.lr_tune_head, cfg.lr_backbone),
        ]
        for stages, epochs, lr_head, lr_backbone in phases:
            if epochs == 0:
                continue
            model.set_trainable(stages)
            groups = [{"params": model.head.parameters(), "lr": lr_head}]
            tuned = [p for p in model.backbone.parameters() if p.requires_grad]
            if tuned:
                groups.append({"params": tuned, "lr": lr_backbone})
            optimiser = torch.optim.AdamW(groups, weight_decay=cfg.weight_decay)
            steps = max(1, len(soils) * cfg.repeats // cfg.batch_soils)
            schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=epochs * steps)
            model.train()
            for _ in range(epochs):
                order = [soils[int(i)] for i in torch.randperm(len(soils), generator=gen)]
                order = (order * (cfg.repeats + 1))[: steps * cfg.batch_soils]
                for start in range(0, len(order), cfg.batch_soils):
                    batch = order[start : start + cfg.batch_soils]
                    views, owner = [], []
                    for i, soil in enumerate(batch):
                        photos = bags[soil]
                        pick = torch.randperm(len(photos), generator=gen)[: cfg.photos_per_soil]
                        for j in pick.tolist():
                            v = random_views(self.images[photos[j].path], cfg.views_per_photo, cfg.view_px, gen)
                            views.append(v)
                            owner += [i] * len(v)
                    x = torch.cat(views).to(self.device, non_blocking=True)
                    idx = torch.tensor(owner, device=self.device)
                    target = torch.tensor(np.stack([curves[s] for s in batch]), dtype=torch.float32, device=self.device)
                    with self._autocast():
                        emb = model.embed(x).float()
                    soil_emb = torch.zeros(len(batch), emb.shape[1], device=self.device).index_add_(0, idx, emb)
                    soil_emb = soil_emb / torch.bincount(idx, minlength=len(batch)).clamp_min(1)[:, None]
                    loss = metric_loss(model.curve(soil_emb), target, self.widths)
                    optimiser.zero_grad(set_to_none=True)
                    scaler.scale(loss).backward()
                    scaler.step(optimiser)
                    scaler.update()
                    schedule.step()
        return model.eval()

    @torch.inference_mode()
    def predict(self, model: BagNet, photos: list[Photo]) -> np.ndarray:
        """Curve of one soil from all ``photos`` (mean embedding over every grid view of every photo)."""
        embs = []
        for photo in photos:
            views = grid_views(self.images[photo.path], self.config.view_px, self.config.max_tiles)
            with self._autocast():
                embs.append(model.embed(views.to(self.device)).float())
        soil = torch.cat(embs).mean(dim=0, keepdim=True)
        return model.curve(soil).cpu().numpy()[0].astype(np.float64)

    def fit_predict(
        self, bags: dict[str, list[Photo]], curves: dict[str, np.ndarray], targets: dict[str, list[Photo]]
    ) -> dict[str, np.ndarray]:
        """Seed-averaged, repaired curves for every target soil."""
        sums: dict[str, np.ndarray] = {}
        for seed in self.config.seeds:
            model = self.fit(bags, curves, seed)
            for soil, photos in targets.items():
                sums[soil] = sums.get(soil, 0) + self.predict(model, photos)
            del model
        return {s: repair(v / len(self.config.seeds)) for s, v in sums.items()}


# ---------------------------------------------------------------------------------------------------- schemes


def cross_validate_cnn(dataset: Dataset, trainer: Trainer, scheme: Scheme, limit: int | None = None) -> Scored:
    """Held-out predictions under ``scheme``, mirroring :func:`soilgsd.application.validation.cross_validate`."""
    result = Scored(scheme)
    curves = {s: dataset.curve_of(s) for s in dataset.train_ids}
    cameras = sorted({p.camera.name for p in dataset.photos if p.sample_id in curves})
    for k, held in enumerate(folds(dataset, scheme)[:limit]):
        train_ids = [s for s in dataset.train_ids if s not in held]
        if scheme is Scheme.CAMERA:
            plans = [(c, [o for o in cameras if o != c], [c]) for c in cameras]
        else:
            plans = [(ALL_CAMERAS, cameras, cameras)]
        for label, fit_cams, test_cams in plans:
            targets = {s: [p for p in dataset.photos_of(s) if p.camera.name in test_cams] for s in held}
            targets = {s: ps for s, ps in targets.items() if ps}
            if not targets:
                continue
            bags = {s: [p for p in dataset.photos_of(s) if p.camera.name in fit_cams] for s in train_ids}
            t0 = time.time()
            for soil, pred in trainer.fit_predict(bags, curves, targets).items():
                result.units.append(UnitScore(soil, label, pred, float(emd(curves[soil], pred))))
            elapsed = time.time() - t0
            print(f"{scheme} fold {k + 1} {label}: {held} {elapsed:.0f}s, running {result.mean:.2f}", flush=True)
    return result


def find_data(root: Path) -> Path:
    """Folder holding ``Training_labels_updated.csv`` under ``root`` (Kaggle mounts vary).

    Raises:
        DataError: none found.
    """
    hits = sorted(root.rglob("Training_labels_updated.csv"))
    if not hits:
        raise DataError(f"no Training_labels_updated.csv under {root}")
    return hits[0].parent


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point; see the module docstring."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    on_kaggle = Path("/kaggle/working").exists()
    parser.add_argument("--data", type=Path, default=Path("/kaggle/input" if on_kaggle else "data/raw"))
    parser.add_argument("--out", type=Path, default=Path("/kaggle/working" if on_kaggle else "runs"))
    parser.add_argument("--cache", type=Path, default=Path("/kaggle/working/cache" if on_kaggle else "data/cache"))
    parser.add_argument("--arch", type=Arch, default=Arch.MOBILENET)
    parser.add_argument("--channels", type=Channels, default=Channels.GREY)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--schemes", type=Scheme, nargs="+", default=[Scheme.SITE, Scheme.CAMERA])
    parser.add_argument("--no-test", action="store_true", help="skip the full fit and test predictions")
    parser.add_argument("--smoke", action="store_true", help="tiny epochs, two folds, random weights")
    args = parser.parse_args(argv)

    config = CnnConfig(arch=args.arch, channels=args.channels, seeds=tuple(args.seeds))
    limit = None
    if args.smoke:
        config = CnnConfig(arch=args.arch, channels=args.channels, seeds=(0,), warm_epochs=1, tune_epochs=1, repeats=1)
        limit = 2
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = KaggleFiles(root=find_data(args.data)).load()
    scaler = PhotoScaler(cache_root=args.cache)
    t0 = time.time()
    images = {p.path: photo_tensor(scaler.load(p), config.channels) for p in dataset.photos}
    print(f"{len(images)} photos loaded in {time.time() - t0:.0f}s on {device}; config {config}", flush=True)
    trainer = Trainer(config, images, device, pretrained=not args.smoke)

    name = config.tag + ("_smoke" if args.smoke else "")
    record: dict[str, object] = {
        "name": name, "features": ["photos-4.5ppm"], "model": "cnn", "params": json.loads(json.dumps(asdict(config))),
        "unit": "sample", "aggregate": "mean-embedding", "sha": "kaggle",
        "created": datetime.now(UTC).isoformat(timespec="seconds"), "schemes": {},
    }  # fmt: skip
    args.out.mkdir(parents=True, exist_ok=True)
    schemes: dict[str, object] = {}
    record["schemes"] = schemes
    for scheme in args.schemes:
        scored = cross_validate_cnn(dataset, trainer, Scheme(scheme), limit)
        schemes[str(scheme)] = scored.to_json()
        print(f"{scheme:7} EMD {scored.mean:7.3f}  (n={len(scored.units)})", flush=True)
        (args.out / f"{name}.json").write_text(json.dumps(record, indent=1))
    if not args.no_test:
        curves = {s: dataset.curve_of(s) for s in dataset.train_ids}
        bags = {s: dataset.photos_of(s) for s in dataset.train_ids}
        preds = trainer.fit_predict(bags, curves, {s: dataset.photos_of(s) for s in dataset.test_ids})
        path = args.out / f"{name}_test.csv"
        write_submission(path, list(dataset.test_ids), np.stack([preds[s] for s in dataset.test_ids]))
        problems = check_submission(path, list(dataset.test_ids))
        print(f"test predictions -> {path}: {problems or 'OK'}", flush=True)
    print(f"done in {time.time() - t0:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
