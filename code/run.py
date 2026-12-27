"""Runs the experiments of Section 6 and writes one JSON file per instance.

python run.py OUT --workers 8                       all 62 instances
python run.py OUT --only images coins 100           one instance

Each file holds for every method
  stay      evaluations after which the relative error stays below the tolerances in "tolerances" until the end (null: not reached)
  trace     rows [relative error, lower level gap, PSNR or test accuracy] at the evaluation numbers in "grid" (last iterate that used at most that many)
  seconds   computing time for 1000 evaluations without records, the smallest of three runs
and the results of the checks of the solution and of assumption (A4) in "info".
"""
import argparse
import json
import os
import platform
import time
from multiprocessing import Pool
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):   # one thread per process, before numpy is loaded
    os.environ.setdefault(_v, "1")

import numpy as np

import problems
from methods import METHODS, norm

BUDGET = 10000
TOLERANCES = (1e-1, 1e-2, 1e-3, 1e-4, 1e-5)
SEEDS = range(100, 110)
INSTANCES = [("example", n, 0) for n in ("1000", "4000")] + [
    (kind, name, seed) for seed in SEEDS for kind, names in (("classification", ("digits", "ionosphere", "heart")), ("images", ("coins", "coffee", "chelsea"))) for name in names]
LIMITS = dict(error_bound=1e-5, a4=1e-8)
SNAPSHOT = 20                                                             # restored images are stored after this number of evaluations (seed 100)


def record(P, method, budget, grid, snapshot=None):
    """Runs a method and returns the numbers for the file, and the iterate after `snapshot` evaluations."""
    scale = np.linalg.norm(P.xs)
    evaluations, errors, rows = [], [], []
    last, picture = [P.x1], [P.x1]

    def row(x):
        return [float(np.linalg.norm(x - P.xs) / scale), P.gap(P.prox_g(x))] + ([P.quality[1](x)] if P.quality else [])

    def callback(k, x):
        while len(rows) < len(grid) and grid[len(rows)] < k:
            rows.append(row(last[0]))
        last[0] = x
        if snapshot is not None and k <= snapshot:
            picture[0] = x
        evaluations.append(int(k))
        errors.append(float(np.linalg.norm(x - P.xs) / scale))

    method(P, budget, callback)
    while len(rows) < len(grid):
        rows.append(row(last[0]))
    k, e = np.array(evaluations), np.array(errors)
    stay = []
    for t in TOLERANCES:
        above = np.flatnonzero(~(e <= t))
        i = above[-1] + 1 if len(above) else 0
        stay.append(int(k[i]) if i < len(k) else None)
    return dict(stay=stay, trace=rows, iterations=len(k), smallest_error=float(e.min())), picture[0]


def run_instance(kind, name, seed, out, budget=BUDGET):
    P = problems.build(kind, name, seed)
    grid = np.unique(np.r_[np.arange(1, 31), np.round(np.logspace(np.log10(30), np.log10(budget), 110)).astype(int)])
    grid = grid[grid <= budget]
    results, pictures = {}, {}
    for key, method in METHODS.items():
        results[key], pictures[key] = record(P, method, budget, grid.tolist(), SNAPSHOT)
        log = []
        if key.startswith("FIBiG"):
            method(P, budget, lambda k, x: None, log=log)
            results[key]["rejected"] = [int(q - sum(r[0] <= q for r in log)) for q in (30, 100, 1000)]
            results[key]["largest_multiplier"] = max(r[5] for r in log)
        times = []
        for _ in range(3):
            start = time.perf_counter()
            method(P, min(budget, 1000), lambda k, x: None)
            times.append(time.perf_counter() - start)
        results[key]["seconds"] = min(times)
    checks = {c: bool(P.info[c] <= limit) for c, limit in LIMITS.items()}
    checks["solver"] = all(s == "Solved" for s in P.info.get("solver", []))
    folder = Path(out)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / ("%s_%s_%d.json" % (kind, name, seed))).write_text(json.dumps(dict(
        kind=kind, name=name, seed=seed, unknowns=int(P.x1.size), info=P.info, checks=checks, quality=P.quality[0] if P.quality else None, tolerances=TOLERANCES, budget=budget,
        grid=grid.tolist(), results=results)))
    if kind == "images" and seed == SEEDS[0]:
        np.savez_compressed(folder / ("images_%s.npz" % name), **{k: np.asarray(v, dtype=np.float32) for k, v in dict(
            image=P.image, start=P.x1, solution=P.xs, **{m.replace(", ", "_").replace(" = ", "").replace("-", "_"): v for m, v in pictures.items()}).items()})
    return checks


def environment():
    import clarabel
    import scipy
    import skimage
    import sklearn
    return dict(platform=platform.system() + " " + platform.machine(), python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                **{"scikit-image": skimage.__version__, "scikit-learn": sklearn.__version__, "clarabel": clarabel.__version__})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", help="folder for the results")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--only", nargs=3, metavar=("KIND", "NAME", "SEED"))
    a = ap.parse_args()
    jobs = [(a.only[0], a.only[1], int(a.only[2]))] if a.only else INSTANCES
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "environment.json").write_text(json.dumps(environment(), indent=1))
    failed = 0
    with Pool(min(a.workers, len(jobs))) as pool:
        for job, r in [(j, pool.apply_async(run_instance, (*j, a.out))) for j in jobs]:
            try:
                checks = r.get()
                print("done", *job, "checks passed" if all(checks.values()) else "CHECK FAILED %s" % checks, flush=True)
            except Exception as error:                                    # report the instance and continue with the others
                failed += 1
                print("ERROR", *job, repr(error), flush=True)
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
