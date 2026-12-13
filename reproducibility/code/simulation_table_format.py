"""Construct Tables 1–4 from simulation summaries, without reading the snapshots."""
from __future__ import annotations

import math
from itertools import product

NS, MS = (200, 400), (5, 20, 80)
LAWS = ('normal', 'laplace', 'chisq5')
SPECS = {
    2: ('single', 'single-new',
        r'Empirical simultaneous coverage (CP, \%) and average full width (AW) for the non-intercept coefficient in the $p=2$ model. Each pair lists Proposed / CLZ. The CLZ bands use density-normalized moments.'),
    5: ('joint', 'joint-new',
        r'Empirical joint coverage (CP, \%) and average full width (AW) for all five coefficients in the $p=5$ model. Each pair lists Proposed / Bonferroni-adjusted CLZ. The CLZ bands use density-normalized moments. A CP of $0.0\%$ denotes zero joint coverage events in 1,000 replications.'),
    1: ('mean', 'mean-new',
        r'Empirical simultaneous coverage (CP, \%) and average full width (AW) for the scalar mean. Each pair lists Proposed / Cai--Hu.'),
    100: ('highd-mean', 'highd-mean',
          r'Empirical joint coverage (CP, \%) and average full width (AW) for the proposed mean-function bands. Each pair lists $p=50$ / $p=100$.'),
}


def metrics(row, prefix):
    cp, aw = (float(row[prefix + suffix]) for suffix in ('_CP', '_AW'))
    if not 0 <= cp <= 1 or not math.isfinite(aw) or aw <= 0:
        raise ValueError('Invalid band coverage or width')
    if abs(cp * 1000 - round(cp * 1000)) > 1e-8:
        raise ValueError('Coverage is inconsistent with 1,000 replications')
    return 100 * cp, aw


def render(lookup, target):
    _, label, caption = SPECS[target]
    lines = [
        r'\begin{table}[!htbp]',
        '\t' + r'\centering',
        '\t' + r'\caption{' + caption + '}',
        '\t' + r'\label{tab:' + label + '}',
        '\t' + r'\small',
        '\t' + r'\setlength{\tabcolsep}{3pt}',
        '\t' + r'\begin{tabular}{rrcccccc}',
        '\t\t' + r'\toprule',
        '\t\t' + r'& & \multicolumn{2}{c}{Gaussian} & \multicolumn{2}{c}{Laplace} & \multicolumn{2}{c}{Standardized $\chi^2_5$} \\',
        '\t\t' + r'\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}',
        '\t\t' + r'$n$ & $m$ & CP (\%) & AW & CP (\%) & AW & CP (\%) & AW \\',
        '\t\t' + r'\midrule',
    ]
    for n in NS:
        if n != NS[0]:
            lines.append('\t\t' + r'\addlinespace[2pt]')
        for m in MS:
            cells = [str(n) if m == MS[0] else '', str(m)]
            for law in LAWS:
                if target == 100:
                    left, right = (metrics(lookup[n, m, law, p], 'paper') for p in (50, 100))
                else:
                    row = lookup[n, m, law, target]
                    left, right = metrics(row, 'paper'), metrics(row, 'comparator')
                cells.extend([f'{left[0]:.1f} / {right[0]:.1f}', f'{left[1]:.3f} / {right[1]:.3f}'])
            lines.append('\t\t' + ' & '.join(cells).lstrip() + r' \\')
    lines.extend(['\t\t' + r'\bottomrule', '\t' + r'\end{tabular}', r'\end{table}'])
    return '\n'.join(lines) + '\n'


def tables(rows):
    lookup = {}
    for row in rows:
        key = int(row['n']), int(row['m']), row['law'], int(row['p'])
        if key in lookup:
            raise ValueError(f'Duplicate cell {key}')
        if (int(row['R']), int(row['degree']), int(row['grid_size']),
                float(row['grid_start']), float(row['grid_end'])) != (1000, 1, 51, .15, .85):
            raise ValueError('Unexpected replication count, degree or grid')
        lookup[key] = row
    if set(lookup) != set(product(NS, MS, LAWS, (1, 2, 5, 50, 100))):
        raise ValueError('Expected all 90 paper design cells')
    return {stem + '.tex': render(lookup, target) for target, (stem, _, _) in SPECS.items()}
