"""Checks for Figure 3, the PBC sensitivity table and its endpoint diagnostic."""
import numpy as np
import pandas as pd

from normalized_clz import normalized_clz_fit
from pbc_results import ROOT, DAYS, endpoint_diagnostic, followup_summary, rebuild_pbc_table
from scb_core import LocalLinear, bandwidth


def test_pbc_table_from_figure_arrays(tmp_path):
    text = rebuild_pbc_table(tmp_path)
    assert text.encode("utf-8") == (ROOT/"reference/tables/pbc.tex").read_bytes()
    data = pd.read_csv(tmp_path/"pbc_summary.csv")
    assert len(data) == 18
    widths = data.pivot(index="coefficient", columns="method", values="AW")
    assert (widths["CLZ normalized"] < widths["Proposed"]).all()
    assert (widths["Proposed"] < widths["CLZ raw"]).all()
    assert data.loc[data.k == 2, ["positive_days", "negative_days"]].isna().all().all()


def test_pbc_sample_and_pooled_endpoints(tmp_path):
    raw = pd.read_csv(ROOT/"data/pbcseq.csv")
    assert followup_summary(raw) == dict(
        visits_through_day_3000=1790, baseline_only=27, with_followup=285,
        median_days_to_first_followup=186, missing_alkaline_phosphatase=49,
        deaths=116, transplants=28, censored=71, later=97,
    )
    # Independently reconstruct the design from unstandardized columns.
    d = raw.loc[raw.day.between(0, 3000) & (raw.bili > 0) & (raw["alk.phos"] > 0)]
    assert (len(d), d.id.nunique()) == (1741, 312)
    z = np.column_stack([d.edema, d.albumin, d.protime, np.log(d["alk.phos"])])
    x = np.column_stack([np.ones(len(d)), d.trt == 1, (z-z.mean(0))/z.std(0)])
    model = LocalLinear(d.id, d.day/3000, x, np.log(d.bili))
    h = bandwidth(model.counts)
    beta, se, residual = normalized_clz_fit(model, DAYS/3000, h)
    with np.load(ROOT/"reference/plotdata/pbc_vcm_comparison.npz") as saved:
        np.testing.assert_allclose(beta, saved["comparator_estimate"], rtol=5e-7, atol=5e-8)
        np.testing.assert_allclose(se, saved["comparator_se"], rtol=5e-7, atol=5e-8)
        q = float(saved["comparator_q"])
    rows = endpoint_diagnostic(tmp_path, model, h, beta, residual, q, se)
    negative = [row for row in rows if row["normalized_upper"] < 0]
    assert [(row["k"],row["day"]) for row in negative] == [
        (3, 2985), (3, 3000), (4, 2970), (4, 2985), (4, 3000)
    ]
    assert all(row["local_linear_upper_fixed_q"] > 0 for row in negative)
    upper = [[row["normalized_upper"], row["local_linear_upper_fixed_q"]]
             for row in negative if row["day"] == 3000]
    np.testing.assert_allclose(upper, [[-.120, .542], [-.327, .354]], atol=.0005, rtol=0)
