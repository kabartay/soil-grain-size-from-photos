"""What do the fixed physical rules (domain/priors.py) cost on the training soils?

Applies PriorRules to the held-out curves of a saved run (default runs/blend.json, site scheme). The coarse ratio of a
held-out soil is its visible d50 over the largest one among the *other* training soils, as at test time. Expected to
be worse: the training soils the rule calls sands are silty. This measures the size of the bet, it does not tune it.
Run: .venv/bin/python scripts/experiments/priors_on_training.py [runs/<name>.json]
"""

from __future__ import annotations

import sys

from soilgsd.adapters.files import KaggleFiles
from soilgsd.application.validation import Scheme, Scored, UnitScore, compare
from soilgsd.domain.metric import emd
from soilgsd.domain.priors import PriorRules
from soilgsd.domain.samples import site_groups
from soilgsd.interfaces.cli import load_run, visible_medians


def main(path: str) -> None:
    dataset = KaggleFiles().load()
    d50 = visible_medians(dataset, workers=4)
    rules = PriorRules()
    groups = site_groups(dataset.train_ids)
    for scheme in (Scheme.SITE, Scheme.CAMERA):
        base = load_run(path)[scheme]
        after = Scored(scheme)
        for unit in base.units:
            others = [d50[s] for s in dataset.train_ids if groups[s] != groups[unit.sample_id]]
            new = rules.apply(unit.pred, coarse_ratio=d50[unit.sample_id] / max(others))
            after.units.append(
                UnitScore(unit.sample_id, unit.camera, new, float(emd(dataset.curve_of(unit.sample_id), new)))
            )
        c = compare(base, after, groups)
        print(
            f"{scheme:7} {c.mean_a:7.3f} -> {c.mean_b:7.3f}  gain {c.gain:+.3f}  CI [{c.ci_low:+.2f}, {c.ci_high:+.2f}]"
        )
        if scheme is Scheme.SITE:
            pairs = zip(base.units, after.units, strict=True)
            changed = [
                (u.sample_id, b.emd, u.emd, rules.sand_weight(b.pred)) for b, u in pairs if abs(u.emd - b.emd) > 0.05
            ]
            for sid, e0, e1, w in sorted(changed, key=lambda t: t[2] - t[1]):
                y = dataset.curve_of(sid)
                print(f"   {sid}  sand w {w:4.2f}  fines {y[3]:5.1f}%  EMD {e0:6.1f} -> {e1:6.1f}")
    print(
        "training soils with under 10% fines and >= 90% passing 2 mm (true clean sands):",
        [s for s in dataset.train_ids if dataset.curve_of(s)[3] < 10 and dataset.curve_of(s)[6] >= 90],
    )


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "runs/blend.json")
