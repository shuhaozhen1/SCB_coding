"""Validate the simulation design and summarize CP, AW and Monte Carlo errors."""
from __future__ import annotations

import csv
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import study

DIMS = {'single': [2], 'joint': [5], 'scalar': [1], 'highd': [50, 100]}
KEY = ('scenario', 'n', 'm', 'law', 'rep')


def key(row):
    return tuple(row[k] for k in KEY)


def check_fit(fit):
    if fit['cp'] not in (0, 1):
        raise ValueError('Invalid coverage indicator')
    if fit.get('failure'):
        if fit['cp'] or fit['aw'] is not None:
            raise ValueError('A failed fit must have zero coverage and no width')
        return
    if not all(math.isfinite(fit[x]) for x in ('q', 'observed_maximum', 'aw')):
        raise ValueError('Nonfinite band summary')
    if fit['aw'] <= 0 or fit['cp'] != int(fit['observed_maximum'] <= fit['q']):
        raise ValueError('Invalid width or coverage statistic')


def check_record(row):
    scenario, n, m, law, rep = key(row)
    if n not in (200, 400) or m not in (5, 20, 80) or law not in study.LAWS or rep < 0:
        raise ValueError(f'Invalid study design: {key(row)}')
    if row['B'] != (1000 if scenario == 'highd' else 2000):
        raise ValueError('Unexpected multiplier count')
    if [z['p'] for z in row['proposed']] != DIMS[scenario]:
        raise ValueError('Wrong target dimensions')
    for fit in row['proposed']:
        check_fit(fit)
        scale = 1. if scenario == 'highd' else study.SCALES[fit['p']][m]
        if fit['scale'] != scale:
            raise ValueError('Unexpected proposed bandwidth scale')
    comp = row['comparator']
    if scenario == 'highd':
        if comp is not None:
            raise ValueError('Unexpected comparator')
        return
    if row['stage'] != (3 if scenario == 'scalar' else 2):
        raise ValueError(f'Wrong simulation stream: {key(row)}')
    check_fit(comp)
    if scenario == 'scalar' or comp.get('failure'):
        return
    losses = [math.inf if x is None else x for x in comp['cv_losses']]
    i = comp['h_index']
    level = .95 if scenario == 'single' else .99
    if (len(losses) != len(study.H) or not 0 <= i < len(study.H)
            or i != losses.index(min(losses)) or not math.isfinite(losses[i])
            or not math.isclose(comp['h'], study.H[i], abs_tol=1e-14)
            or comp['critical_level'] != level
            or not math.isclose(comp['q'], study.critical_values()[n, m, i, level], rel_tol=1e-12)):
        raise ValueError(f'Inconsistent CV or reference quantile: {key(row)}')


def metrics(fits, prefix):
    if not fits:
        return {prefix + '_' + k: '' for k in ('CP', 'AW', 'CP_MCSE', 'AW_MCSE', 'failures')}
    r = len(fits)
    cp = sum(f['cp'] for f in fits) / r
    widths = [f['aw'] for f in fits if not f.get('failure')]
    k = len(widths)
    return {prefix + '_CP': cp, prefix + '_AW': math.fsum(widths) / k if k else '',
            prefix + '_CP_MCSE': math.sqrt(cp * (1 - cp) / r),
            prefix + '_AW_MCSE': float(np.std(widths, ddof=1) / math.sqrt(k)) if k > 1 else '',
            prefix + '_failures': r - k}


def summarize(records, expected_reps=None):
    seen = set()
    groups = defaultdict(list)
    for row in records:
        k = key(row)
        if k in seen:
            raise ValueError(f'Duplicate dataset: {k}')
        check_record(row)
        seen.add(k)
        for fit in row['proposed']:
            groups[k[:-1] + (fit['p'],)].append((row, fit))

    result = []
    for (scenario, n, m, law, p), group in sorted(groups.items()):
        if expected_reps and {r['rep'] for r, _ in group} != set(range(expected_reps)):
            raise ValueError(f'Incomplete replications: {(scenario, n, m, law, p)}')
        fits = [f for _, f in group]
        comp = [r['comparator'] for r, _ in group if r['comparator'] is not None]
        name = {'highd': '', 'scalar': 'Cai-Hu'}.get(scenario, 'CLZ normalized')
        row = dict(scenario=scenario, target_p=100 if scenario == 'highd' else p,
                   p=p, n=n, m=m, law=law, R=len(group), B=group[0][0]['B'],
                   degree=1, grid_start=.15, grid_end=.85, grid_size=51,
                   paper_scale=fits[0]['scale'], paper_h=fits[0]['h'], comparator=name)
        row.update(metrics(fits, 'paper'))
        row.update(metrics(comp, 'comparator'))
        if scenario in ('single', 'joint'):
            indices = [f['h_index'] for f in comp if not f.get('failure')]
            counts = [indices.count(i) for i in range(len(study.H))]
        else:
            counts = [''] * len(study.H)
        row.update({f'cv_count_{i}': count for i, count in enumerate(counts)})
        result.append(row)
    return result


def write_summary(rows, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def check_summary(rows, reference: Path):
    with reference.open(encoding='utf-8', newline='') as stream:
        expected = list(csv.DictReader(stream))
    if len(rows) != 90 or len(expected) != len(rows):
        raise ValueError('Expected all 90 study cells')
    for actual, saved in zip(rows, expected, strict=True):
        if actual.keys() != saved.keys():
            raise ValueError('Unexpected summary columns')
        for name, value in actual.items():
            if isinstance(value, float):
                if math.isclose(value, float(saved[name]), rel_tol=2e-12, abs_tol=2e-14):
                    continue
            elif str(value) == saved[name]:
                continue
            raise ValueError(f'{actual["scenario"]}, {name}: {value} vs {saved[name]}')
