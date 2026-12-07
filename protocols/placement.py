"""Cross-placement generalisation: train on sensors worn at some body positions, test on another position, on new
people (data_processing.placement: RealWorld, Shoaib, DSADS, PAMAP2, MHEALTH; 3 s at 20 Hz, accelerometer with
gravity + gyroscope, each dataset with its own classes).

  --mode matrix  one model per training placement A; tested on every placement B (B = A is the within-placement
                 score). Variant <dataset>-<A>.
  --mode lopo    leave one placement out: trained on all the other placements, tested on the held-out one.
                 Variant <dataset>-lopo-<B>.

Subjects are split once per dataset (sorted ids): the last 30 % test, the 15 % before them validation, the rest
training; the same people at every placement, so the placements differ only by where the sensor is worn. Training
recipe as protocols.subject_split (5000 steps of batch 256, best validation weights), validation on the training
placements' validation people.
"""
import numpy as np

from data_processing import placement as data_placement

from . import base, subject_split
from .subject_split import CONTEXT

NAME = "placement"
VARIANTS = tuple(data_placement.PLACEMENTS)
MODES = ("matrix", "lopo")


def add_args(parser):
    parser.add_argument("--dataset", nargs="+", choices=VARIANTS, default=["realworld", "shoaib"])
    parser.add_argument("--mode", nargs="+", choices=MODES, default=list(MODES))
    parser.add_argument("--placements", nargs="+", help="only these training (matrix) / held-out (lopo) placements")


def subjects(dataset):
    """(train, validation, test) subject ids."""
    ids = np.unique(data_placement.read(dataset, data_placement.PLACEMENTS[dataset][0])[2])
    n_test, n_val = int(round(0.3 * len(ids))), max(1, int(round(0.15 * len(ids))))
    return ids[:-n_test - n_val], ids[-n_test - n_val:-n_test], ids[-n_test:]


def part(dataset, placements, ids):
    xs, ys = [], []
    for p in placements:
        x, y, s = data_placement.read(dataset, p)
        keep = np.isin(s, ids)
        xs.append(x[keep]), ys.append(y[keep])
    return np.concatenate(xs), np.concatenate(ys)


def jobs(dataset, mode, only=None):
    """[(variant, training placements, {test name: placement})]."""
    places = data_placement.PLACEMENTS[dataset]
    out = []
    for p in places:
        if only and p not in only:
            continue
        if mode == "matrix":
            out.append((f"{dataset}-{p}", [p], {q: q for q in places}))
        else:
            out.append((f"{dataset}-lopo-{p}", [q for q in places if q != p], {p: p}))
    return out


def run(spec, args, seed):
    for dataset in args.dataset:
        tr_ids, val_ids, te_ids = subjects(dataset)
        n_classes = len(data_placement.CLASSES[dataset])
        for mode in args.mode:
            for variant, train_places, test_places in jobs(dataset, mode, args.placements):
                if base.done(NAME, variant, spec, seed) and not args.force:
                    print(f"skip {NAME}/{variant}/{spec.id()}/seed{seed} (exists)")
                    continue
                xtr, ytr = part(dataset, train_places, tr_ids)
                val = part(dataset, train_places, val_ids)
                tests = {name: part(dataset, [p], te_ids) for name, p in test_places.items()}
                if spec.classical:
                    result, arrays = base.classical(spec, xtr, ytr, tests, CONTEXT, seed, n_classes)
                else:
                    result, arrays = subject_split.neural_steps(spec, xtr, ytr, val, tests, seed, n_classes)
                result.update(dataset=dataset, mode=mode, train_placements=train_places,
                              subjects={"train": tr_ids.tolist(), "validation": val_ids.tolist(),
                                        "test": te_ids.tolist()})
                print(base.save(NAME, variant, spec, seed, result, arrays), "|",
                      ", ".join(f"{t} {s['accuracy']:.3f}" for t, s in result["scores"].items()), flush=True)
