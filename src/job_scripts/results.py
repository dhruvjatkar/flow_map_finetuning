#!/usr/bin/env python3
"""Read evaluation JSON files (standard library only).

    results.py check imagenet|t2i <json>     compare a released checkpoint with its reference values
    results.py table <eval_runs folder>      mean ± sd over seeds for every run, per NFE
"""
import glob
import json
import os
import re
import statistics
import sys

COLS = ["HPSv2", "PickScore", "ImageReward", "DreamSim", "CLIP"]
# REPRODUCE.md: ImageNet seed 0 at NFE 1, and text-to-image step 1460 at NFE 4.
EXPECTED = {"imagenet": [0.3186, 20.216, 0.623, 0.4826, 0.2098],
            "t2i": [0.401, 22.97, 1.383, 0.250, 0.220]}
TOLERANCE = 0.02  # relative


def read(path):
    d = json.load(open(path))
    q, v = d["quality"], d["diversity"]
    suffix = "_on_div_classes" if "hps_on_div_classes" in q else ""
    vals = [q.get(k + suffix, {}).get("mean") for k in ("hps", "pickscore", "imagereward")]
    return vals + [v[k + "_pairwise_l2sq"]["mean"] for k in ("dreamsim", "clip")]


def check(bench, path):
    ok = True
    for name, got, want in zip(COLS, read(path), EXPECTED[bench]):
        good = got is not None and abs(got - want) <= TOLERANCE * abs(want)
        ok &= good
        print(f"  {name:<12} got {'missing' if got is None else format(got, '.4f'):<9} "
              f"expected {want:<8} {'ok' if good else 'MISMATCH'}")
    if not ok:
        sys.exit(f"{bench}: metrics do not match the released checkpoint; fix this before training")


def table(root):
    groups = {}
    for path in glob.glob(os.path.join(root, "*_s*", "nfe*", "*.json")):
        run, nfe = path.split(os.sep)[-3:-1]
        m = re.fullmatch(r"(.+)_s(\d+)", run)
        if m:
            groups.setdefault((m[1], int(nfe[3:])), {})[int(m[2])] = read(path)
    if not groups:
        sys.exit(f"no results under {root}")
    print("| run | NFE | seeds | " + " | ".join(COLS) + " |")
    print("|---" * (len(COLS) + 3) + "|")
    for (name, nfe), runs in sorted(groups.items()):
        cells = []
        for col in zip(*runs.values()):
            if None in col:
                cells.append("missing")
            else:
                sd = f" ± {statistics.stdev(col):.4f}" if len(col) > 1 else ""
                cells.append(f"{statistics.mean(col):.4f}{sd}")
        print(f"| {name} | {nfe} | {','.join(map(str, sorted(runs)))} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "check" and sys.argv[2] in EXPECTED:
        check(*sys.argv[2:])
    elif len(sys.argv) == 3 and sys.argv[1] == "table":
        table(sys.argv[2])
    else:
        sys.exit(__doc__)
