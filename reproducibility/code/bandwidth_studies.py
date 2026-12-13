"""Supplementary bandwidth experiments, independent of the tabulated runs.

Stage 1 reconstructs the coefficient pilot under an assumed seed namespace.
Stage 2 for p=1 is the scalar sensitivity sample. Table 3 uses stage 3.
Neither computation changes the bandwidth constants used in study.one.
"""
import csv
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from statistics import mean

import numpy as np
from threadpoolctl import threadpool_limits
import study


REFERENCE = study.ROOT / "reference" / "bandwidth"
CANDIDATES = (.5, .65, .8, 1., 1.25, 1.5)
ALTERNATIVE = {5: .65, 20: 1.5, 80: 1.}
SIZES = (200, 400)


def _fit(job):
    n, m, p, law, rep = job
    stage, B = (2, 2000) if p == 1 else (1, 1000)
    model, xi, _ = study.generate_vcm(n, m, p, law, rep, stage=stage)
    h0 = study.bandwidth(model.counts)
    scales = CANDIDATES
    if p == 1:
        scales = (1., ALTERNATIVE[m]) if ALTERNATIVE[m] != 1. else (1.,)
    columns = [1] if p == 2 else list(range(p))
    values = {}
    for c in scales:
        fit = study.multiplier_band(model, study.GRID, h0 * c, B=B,
                                    components=columns, multipliers=xi[:B])
        result = study.summarize_band(fit, p, study.GRID)
        values[c] = (result["cp"], result["aw"])
    return values


def _pilot(pool, reps):
    for p, m in product((2, 5), ALTERNATIVE):
        cells = {}
        for n in SIZES:
            jobs = ((n, m, p, "normal", r) for r in range(reps))
            cells[n] = list(pool.map(_fit, jobs, chunksize=2))
        rows = []
        for c in CANDIDATES:
            hits = [sum(f[c][0] for f in cells[n]) for n in SIZES]
            width = mean(f[c][1] for n in SIZES for f in cells[n])
            rows.append(dict(p=p, m=m, R=reps, scale=c, covered_n200=hits[0],
                             covered_n400=hits[1], mean_width=width))

        def score(r):
            # Use exact integer differences to preserve ties at 95%.
            error = sum((100 * r[f"covered_n{n}"] - 95 * reps)**2 for n in SIZES)
            return error, r["mean_width"]

        winner = min(rows, key=score)
        for row in rows:
            yield dict(row, minimizer=int(row is winner), paper_scale=study.SCALES[p][m])


def _sensitivity(pool, reps):
    for n, m, law in product(SIZES, ALTERNATIVE, study.LAWS):
        jobs = ((n, m, 1, law, r) for r in range(reps))
        fits = list(pool.map(_fit, jobs, chunksize=4))
        c = ALTERNATIVE[m]
        row = dict(n=n, m=m, law=law, R=reps, baseline_scale=1., alternative_scale=c)
        for name, scale in (("baseline", 1.), ("alternative", c)):
            row[name+"_CP"] = mean(f[scale][0] for f in fits)
            row[name+"_AW"] = mean(f[scale][1] for f in fits)
        row["baseline_only"] = sum(f[1.][0] > f[c][0] for f in fits)
        row["alternative_only"] = sum(f[1.][0] < f[c][0] for f in fits)
        yield row


def _write(output, name, rows, check):
    if check:
        with (REFERENCE / name).open(newline="") as stream:
            for actual, expected in zip(rows, csv.DictReader(stream), strict=True):
                for field, value in actual.items():
                    if field.endswith(("_AW", "_width")):
                        np.testing.assert_allclose(value, float(expected[field]), rtol=5e-7, atol=5e-8)
                    elif str(value) != expected[field]:
                        raise ValueError(f"{name}: {field} differs for {expected}")
    with (output / name).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(name, len(rows), "rows", "verified" if check else "(exploratory)", flush=True)


def run(output, workers, reps=None):
    """Recompute all cells, or run a small exploratory sample per cell."""
    if workers < 1 or (reps is not None and reps < 1):
        raise ValueError("workers and reps must be positive")
    output = Path(output)
    if output.resolve().is_relative_to((study.ROOT / "reference").resolve()):
        raise ValueError("Choose an output folder outside reference/")
    output.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(workers, initializer=threadpool_limits, initargs=(1,)) as pool:
        _write(output, "coefficient-pilot.csv", list(_pilot(pool, reps or 300)), reps is None)
        _write(output, "scalar-sensitivity.csv", list(_sensitivity(pool, reps or 1000)), reps is None)
