"""PBC regression Table 5 and the checks reported in Appendix E.3."""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DAYS = np.arange(0, 3001, 15)
LABELS = [
    "Intercept", "D-penicillamine", "Edema (standardized)",
    "Albumin (standardized)", "Prothrombin time (standardized)",
    "Log alkaline phosphatase (standardized)",
]
TABLE_NAMES = [
    "Intercept", "Treatment", "Edema", "Albumin", "Prothrombin time",
    r"\shortstack[l]{Log alkaline\\phosphatase}",
]
TABLE_HEAD = r"""\begin{table}[!htbp]
\centering
\caption{PBC regression bands for the treatment indicator and four
standardized clinical covariates, with an intercept. AW is the full
width averaged over 201 grid points. Each range gives the first and
last days of consecutive grid points, 15 days apart, at which the band
lies above $(+)$ or below $(-)$ zero. A dash denotes no such points.}
\label{tab:pbc-clz-sensitivity}
\smallskip
\small
\setlength{\tabcolsep}{3pt}
\renewcommand{\arraystretch}{1.06}
\begin{tabular}{@{}llrcl@{}}
\toprule
Coefficient & Method & AW & Sign & Days on which the band excludes zero\\
\midrule"""


def _runs(mask):
    """Endpoints of consecutive runs on the integer day grid."""
    ix = np.flatnonzero(mask)
    groups = np.split(ix, np.flatnonzero(np.diff(ix) > 1) + 1)
    return ", ".join(f"{DAYS[g[0]]}--{DAYS[g[-1]]}" for g in groups if len(g))


def _write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def rebuild_pbc_table(output, source=None):
    """Recompute each Table 5 row from retained or freshly fitted bands."""
    output = Path(output)
    if source is None:
        source = ROOT / "reference/plotdata/pbc_vcm_comparison.npz"
    rows = []
    with np.load(source, allow_pickle=False) as arrays:
        np.testing.assert_allclose(arrays["days"], DAYS, rtol=0, atol=1e-10)
        for method, key in (("Proposed", "proposed"), ("CLZ normalized", "comparator"),
                            ("CLZ raw", "raw")):
            fit = "comparator" if key == "raw" else key
            beta, q = arrays[fit+"_estimate"], arrays[fit+"_q"]
            se = arrays[key+"_se"]
            lower, upper = arrays[key+"_lower"], arrays[key+"_upper"]
            if beta.shape != (201, 6) or np.any(se <= 0) or not np.isfinite(se).all():
                raise ValueError(f"Invalid regression data for {method}")
            # Independent direct local fits and prefix sums may differ at roundoff.
            for saved, rebuilt in ((lower, beta-q*se), (upper, beta+q*se)):
                np.testing.assert_allclose(saved, rebuilt, rtol=5e-7, atol=5e-8)
                np.testing.assert_array_equal(np.sign(saved), np.sign(rebuilt))
            for k, name in enumerate(LABELS):
                rows.append(dict(k=k+1, coefficient=name, method=method,
                                 AW=float(np.mean(upper[:, k]-lower[:, k])),
                                 positive_days=_runs(lower[:, k] > 0),
                                 negative_days=_runs(upper[:, k] < 0)))
    rows.sort(key=lambda row: row["k"])
    lines = [TABLE_HEAD]
    for row in rows:
        first = row["method"] == "Proposed"
        if first and row["k"] > 1:
            lines.append(r"\addlinespace")
        name = TABLE_NAMES[row["k"]-1] if first else ""
        left = [name, row["method"], format(row["AW"], ".3f")]
        signs = [(sym, row[col]) for sym, col in (("$+$", "positive_days"), ("$-$", "negative_days"))
                 if row[col]]
        for sign, days in signs or [("", "---")]:
            cells = [*left, sign, days]
            lines.append((cells[0] + "".join((" & " + text if text else " &")
                                            for text in cells[1:])) + r"\\")
            left = ["", "", ""]
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])
    table = "\n".join(lines)
    if table != (ROOT / "reference/tables/pbc.tex").read_text(encoding="utf-8"):
        raise ValueError("PBC regression table does not match the manuscript")
    output.mkdir(parents=True, exist_ok=True)
    (output / "pbc.tex").write_bytes(table.encode("utf-8"))
    _write_csv(output / "pbc_summary.csv", rows)
    return table


def endpoint_diagnostic(output, model, h, beta, residual, q, se):
    """Replace just the standard error at the last three PBC time points."""
    rows = []
    for j in range(-3, 0):
        u = (model.t - DAYS[j]/3000) / h
        inside = np.abs(u) < 1
        design = np.column_stack((model.x[inside], model.x[inside]*u[inside, None]))
        right = design.T * (.75 * (1-u[inside]**2) / h)
        weights = np.linalg.solve(right @ design, right)[:model.p]
        np.testing.assert_allclose(weights @ model.y[inside], beta[j], rtol=5e-7, atol=5e-8)
        contributions = (weights * residual[inside]).T
        linear = np.linalg.norm(contributions, axis=0)
        by_patient = np.zeros((model.n, model.p))
        np.add.at(by_patient, model.sid[inside], contributions)
        clustered = np.linalg.norm(by_patient, axis=0)
        for k, name in enumerate(LABELS):
            rows.append(dict(k=k+1, coefficient=name, day=int(DAYS[j]),
                             visits=int(inside.sum()), patients=len(np.unique(model.sid[inside])),
                             estimate=beta[j, k], q_fixed=q, normalized_se=se[j, k],
                             normalized_upper=beta[j, k] + q*se[j, k],
                             local_linear_se=linear[k],
                             local_linear_upper_fixed_q=beta[j, k] + q*linear[k],
                             local_linear_cluster_se=clustered[k]))
    rows.sort(key=lambda row: row["k"])
    _write_csv(output / "pbc_endpoint_diagnostic.csv", rows)
    return rows


def followup_summary(raw):
    """Summarize visit timing, censoring and missing ALP before case filtering."""
    within = raw.loc[raw.day.between(0, 3000)].sort_values(["id", "day"])
    grouped = within.groupby("id")
    first_followup = within.loc[within.day > 0].groupby("id").day.min()
    if (grouped.day.min() != 0).any() or (grouped[["futime", "status"]].nunique() != 1).any().any():
        raise ValueError("Unexpected baseline or outcome records")
    patients = grouped.first()
    by_day = patients.loc[patients.futime <= 3000, "status"].value_counts()
    return dict(visits_through_day_3000=len(within), baseline_only=int((grouped.size() == 1).sum()),
                with_followup=len(first_followup), median_days_to_first_followup=float(first_followup.median()),
                missing_alkaline_phosphatase=int(within["alk.phos"].isna().sum()),
                deaths=int(by_day.get(2, 0)), transplants=int(by_day.get(1, 0)),
                censored=int(by_day.get(0, 0)), later=int((patients.futime > 3000).sum()))
