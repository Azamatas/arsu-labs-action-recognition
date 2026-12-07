"""Train and test on one dataset, split by user: each of the six DAGHAR datasets (KuHar, MotionSense, RealWorld_thigh,
RealWorld_waist, UCI, WISDM) with DAGHAR's own train / validation / test users (3 s windows at 20 Hz, accelerometer +
gyroscope, gravity removed, 6 classes). --rates also tests on copies of the test windows decimated to 10 / 5 / 2 / 1 Hz
and interpolated back to 20 Hz (cross_dataset.degrade); those runs are stored under the variant <dataset>-rates.

Neural models: the same budget for every model and dataset, whatever its size: 5000 steps of batch 256 (drawn with
replacement), Adam 1e-3 (CNN 5e-4), no augmentation; every 100 steps the validation accuracy is checked and the best
weights are kept and scored on the test users (a fixed number of epochs under-trained the end-to-end models on the
small datasets). The FIN is pretrained on every single axis of the training windows.
"""
import numpy as np

from data_processing import daghar
from data_processing.activities import DAGHAR

from bifin import train

from . import base
from .models import Context

NAME = "subject_split"
VARIANTS = daghar.DOMAINS
STEPS, BATCH, EVAL_EVERY, LR = 5000, 256, 100, 1e-3
CONTEXT = Context(max_lag=30)


def add_args(parser):
    parser.add_argument("--dataset", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    parser.add_argument("--rates", action="store_true", help="also test at 10 / 5 / 2 / 1 Hz")


def data(dataset):
    """(train x, y, validation (x, y), {test name: (x, y)}, classes)."""
    return (*daghar.read(dataset, "train"), daghar.read(dataset, "validation"),
            {f"{dataset} test users": daghar.read(dataset, "test")}, DAGHAR)


def neural_steps(spec, xtr, ytr, val, tests, seed, n_classes):
    spec.setup(xtr, CONTEXT)
    model = spec.build(xtr.shape[1], xtr.shape[2], n_classes, CONTEXT, seed, xtr)
    domains = [(train.tensors(*spec.inputs(xtr)), train.tensors(ytr.astype(np.int64))[0])]
    lr = spec.lr or LR
    val_in = (train.tensors(*spec.inputs(val[0])), val[1])
    val_acc, step = train.fit_steps(model, domains, STEPS, lr, seed, BATCH, val_in, EVAL_EVERY, frozen=spec.frozen)
    preds = {name: train.predict(model, train.tensors(*spec.inputs(x))) for name, (x, _) in tests.items()}
    result = {"steps": STEPS, "batch": BATCH, "lr": lr, "best_step": step, "val_accuracy": val_acc,
              "train_windows": int(len(ytr)),
              "scores": {name: base.scores(y, preds[name], n_classes) for name, (_, y) in tests.items()}}
    arrays = {f"truth|{name}": y for name, (_, y) in tests.items()}
    arrays.update({f"pred|{name}": preds[name] for name in tests})
    return result, arrays


def run(spec, args, seed):
    from .cross_dataset import RATES, degrade

    for dataset in args.dataset:
        variant = dataset + ("-rates" if args.rates else "")
        if base.done(NAME, variant, spec, seed) and not args.force:
            print(f"skip {NAME}/{variant}/{spec.id()}/seed{seed} (exists)")
            continue
        xtr, ytr, val, tests, classes = data(dataset)
        if args.rates:
            for name, (xt, yt) in list(tests.items()):
                for r in RATES:
                    tests[f"{name} @ {r} Hz"] = (degrade(xt, r), yt)
        if spec.classical:
            result, arrays = base.classical(spec, xtr, ytr, tests, CONTEXT, seed, len(classes))
        else:
            result, arrays = neural_steps(spec, xtr, ytr, val, tests, seed, len(classes))
        print(base.save(NAME, variant, spec, seed, result, arrays), "|",
              ", ".join(f"{t} {s['accuracy']:.3f}" for t, s in result["scores"].items()), flush=True)
