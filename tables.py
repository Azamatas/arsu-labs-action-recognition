"""Collect every result in results/ into RESULTS.md: mean +- s.d. over seeds (s.d. with ddof 1; '-' for one seed).

    python tables.py
"""
import glob
import json
import os
from collections import defaultdict

import numpy as np

from data_processing import daghar

ROOT = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(ROOT, "results")


def load():
    rows = []
    for f in glob.glob(os.path.join(RESULTS, "*", "*", "*", "seed*.json")):
        with open(f, encoding="utf-8") as fh:
            rows.append(json.load(fh))
    return rows


def ms(values, scale=100, digits=1):
    values = [v for v in values if v is not None]  # imported runs may lack macro F1
    if not values:
        return "-"
    v = scale * np.asarray(values, float)
    sd = f" ± {v.std(ddof=1):.{digits}f}" if len(v) > 1 else ""
    return f"{v.mean():.{digits}f}{sd}"


def seeds(rs):
    return ",".join(str(s) for s in sorted(r["seed"] for r in rs))


def cost(rs):
    r = rs[0]
    if "mflops_spectral" in r:
        return f"{r['params_spectral']:,} / {r['mflops_spectral']:.3f}"
    if "params" in r:
        return f"{r['params']:,}" + (f" / {r['mflops']:.3f}" if "mflops" in r else "")
    return ""


def per_test_tables(rows, protocol, title, best=False):
    lines = []
    by_variant = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r["protocol"] == protocol:
            by_variant[r["variant"]][r["model"]].append(r)
    for variant in sorted(by_variant):
        models = by_variant[variant]
        tests = list(next(iter(models.values()))[0]["scores"])
        lines += [f"### {title}: {variant}", ""]
        head = "| model | params / MFLOPs | seeds | " + " | ".join(f"{t}: acc / F1" for t in tests) + " |"
        if best:
            head = head[:-2] + " | " + " | ".join(f"{t}: acc at best val. epoch" for t in tests) + " |"
        lines += [head, "|---|---:|---|" + "---:|" * (len(tests) * (2 if best else 1))]
        for m in sorted(models):
            rs = models[m]
            cells = [f"{ms([r['scores'][t]['accuracy'] for r in rs])} / {ms([r['scores'][t]['macro_f1'] for r in rs])}"
                     for t in tests]
            if best:
                cells += [ms([r["scores_best"][t]["accuracy"] for r in rs if "scores_best" in r]) for t in tests]
            lines.append(f"| {m} | {cost(rs)} | {seeds(rs)} | " + " | ".join(cells) + " |")
        lines.append("")
    return lines


def daghar_table(rows):
    """Models x targets; the mean column averages the six targets per seed, then over the seeds that have all six."""
    lines = []
    for suffix, title in (("", "accelerometer + gyroscope"), ("-accel", "accelerometer only")):
        by_model = defaultdict(lambda: defaultdict(dict))
        for r in rows:
            if r["protocol"] == "daghar_lodo" and r["variant"] == r["variant"].split("-")[0] + suffix:
                by_model[r["model"]][r["seed"]][r["variant"].split("-")[0]] = r
        if not by_model:
            continue
        lines += [f"### DAGHAR leave-one-dataset-out, {title}: target accuracy %", "",
                  "| model | params / MFLOPs | seeds | " + " | ".join(daghar.DOMAINS) + " | mean |",
                  "|---|---:|---|" + "---:|" * (len(daghar.DOMAINS) + 1)]
        for m in sorted(by_model):
            per_seed = by_model[m]
            cells = []
            for t in daghar.DOMAINS:
                v = [per_seed[s][t]["scores"][t]["accuracy"] for s in per_seed if t in per_seed[s]]
                cells.append(ms(v) if v else "-")
            full = [s for s in per_seed if len(per_seed[s]) == len(daghar.DOMAINS)]
            mean = ms([np.mean([per_seed[s][t]["scores"][t]["accuracy"] for t in daghar.DOMAINS]) for s in full])
            any_r = [r for s in per_seed for r in per_seed[s].values()]
            lines.append(f"| {m} | {cost(any_r)} | {','.join(map(str, sorted(full))) or '-'} | " + " | ".join(cells)
                         + f" | **{mean if full else '-'}** |")
        lines.append("")
    return lines


def subject_split_tables(rows):
    """Models x datasets, accuracy and macro F1 (last epoch); the mean averages the datasets per seed, then over the
    seeds that have all of them."""
    from protocols.subject_split import NAME, VARIANTS
    by_model = defaultdict(lambda: defaultdict(dict))
    for r in rows:
        if r["protocol"] == NAME and r["variant"] in VARIANTS:  # --rates runs have their own variants
            by_model[r["model"]][r["seed"]][r["variant"]] = next(iter(r["scores"].values()))
    if not by_model:
        return []
    lines = []
    for metric, title in (("accuracy", "accuracy %"), ("macro_f1", "macro F1 %")):
        lines += [f"### Subject split: {title}", "",
                  "| model | params / MFLOPs | seeds | " + " | ".join(VARIANTS) + " | mean |",
                  "|---|---:|---|" + "---:|" * (len(VARIANTS) + 1)]
        for m in sorted(by_model):
            per_seed = by_model[m]
            cells = [ms([per_seed[s][d][metric] for s in per_seed if d in per_seed[s]]) for d in VARIANTS]
            full = [s for s in per_seed if len(per_seed[s]) == len(VARIANTS)]
            mean = ms([np.mean([per_seed[s][d][metric] for d in VARIANTS]) for s in full]) if full else "-"
            any_r = [r for r in rows if r["protocol"] == NAME and r["model"] == m and r["variant"] == VARIANTS[0]]
            lines.append(f"| {m} | {cost(any_r) if any_r else ''} | {','.join(map(str, sorted(full))) or '-'} | "
                         + " | ".join(cells) + f" | **{mean}** |")
        lines.append("")
    return lines


def placement_tables(rows):
    """Per dataset: a summary (same placement / other placements / held-out placement, accuracy %), then the
    train x test matrix of every model. Means over seeds per cell; summary columns average the cells."""
    from data_processing.placement import PLACEMENTS
    from protocols.placement import NAME
    acc = defaultdict(list)  # (dataset, model, mode, train, test) -> accuracies
    for r in rows:
        if r["protocol"] != NAME:
            continue
        held = r["variant"].split("-lopo-")[-1] if r["mode"] == "lopo" else None
        for test, s in r["scores"].items():
            train_p = held and "others" or r["train_placements"][0]
            acc[(r["dataset"], r["model"], r["mode"], train_p, test)].append(100 * s["accuracy"])
    lines = []
    for ds in PLACEMENTS:
        places = PLACEMENTS[ds]
        models = sorted({k[1] for k in acc if k[0] == ds})
        if not models:
            continue
        mean = {k: np.mean(v) for k, v in acc.items() if k[0] == ds}
        lines += [f"### Cross-placement: {ds} (accuracy %)", "",
                  "| model | same placement | other placements | held-out placement (lopo) |", "|---|---:|---:|---:|"]
        for m in models:
            diag = [mean[k] for k in mean if k[1] == m and k[2] == "matrix" and k[3] == k[4]]
            off = [mean[k] for k in mean if k[1] == m and k[2] == "matrix" and k[3] != k[4]]
            lopo = [mean[k] for k in mean if k[1] == m and k[2] == "lopo"]
            f = lambda v: f"{np.mean(v):.1f}" if v else "-"  # noqa: E731
            lines.append(f"| {m} | {f(diag)} | {f(off)} | {f(lopo)} |")
        lines.append("")
        for m in models:
            if not any(k[1] == m and k[2] == "matrix" for k in mean):
                continue
            lines += [f"{ds}, {m}: rows = training placement, columns = test placement; last row = trained on the "
                      "other placements", "", "| train \\ test | " + " | ".join(places) + " |",
                      "|---|" + "---:|" * len(places)]
            for tp in list(places) + ["others"]:
                mode = "lopo" if tp == "others" else "matrix"
                cells = [f"{mean[(ds, m, mode, tp, q)]:.1f}" if (ds, m, mode, tp, q) in mean else "-" for q in places]
                lines.append(f"| {tp} | " + " | ".join(cells) + " |")
            lines.append("")
    return lines


def main(out=os.path.join(ROOT, "RESULTS.md")):
    rows = load()
    lines = ["# Results", "", "Generated by `python tables.py` from `results/`; do not edit by hand. Accuracy and "
             "macro F1 in %, mean ± s.d. over the listed seeds. Model ids: "
             "bifin-w(filters)-k(kernel)-e(embedding)-h(head)[-circ]-(statistical features)[-pooling][-random][-wnorm] "
             "(-wnorm: each window channel over its own s.d. before the FIN); "
             "suffix -keras / -old: runs of the old scripts. params / MFLOPs per window (FIN models: spectral form "
             "when circular, else convolutional; statistical features included).", ""]
    lines += ["## Cross-dataset (10 s windows, WISDM <-> MotionSense)", ""]
    lines += per_test_tables(rows, "cross_dataset", "cross-dataset")
    lines += ["## Within-dataset", ""]
    lines += per_test_tables(rows, "within_dataset", "within-dataset")
    lines += ["## Data scarcity (WISDM, few labelled users)", ""]
    lines += per_test_tables(rows, "scarcity", "data scarcity", best=True)
    lines += ["## DAGHAR", ""]
    lines += daghar_table(rows)
    lines += ["## Subject split (train and test on one dataset, split by user; 3 s windows, accelerometer + "
              "gyroscope)", "", "5000 steps, weights with the best validation accuracy; 6 classes. "
              "params / MFLOPs for one window.", ""]
    lines += subject_split_tables(rows)
    lines += ["## Cross-placement (train on some body positions, test on another, new people; 3 s windows, "
              "accelerometer with gravity + gyroscope)", "", "Same recipe as the subject split.", ""]
    lines += placement_tables(rows)
    with open(out, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"{len(rows)} results -> {out}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=os.path.join(ROOT, "RESULTS.md"))
    main(parser.parse_args().out)
