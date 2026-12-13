# Reproducing the numerical results

Run the commands below from this directory. Python 3.12.14 and the packages
in [requirements-lock.txt](requirements-lock.txt) were used for verification.
The package includes the numerical code, the public PBC data and all required
reference inputs. After installation, it runs offline without R or LaTeX.

## Install and reproduce the paper

```bash
python -m venv .venv
# On macOS or Linux
source .venv/bin/activate
# On Windows PowerShell use .\.venv\Scripts\Activate.ps1 instead
python -m pip install -r requirements-lock.txt
python reproduce.py check
python reproduce.py figures
python -m pytest tests -q
```

The [compatible requirements](requirements.txt) allow other package versions
when a locked wheel is unavailable. Numerical tolerances and PDF rendering
can depend on the linear algebra libraries and installed fonts.

`check` verifies the SHA-256 manifest, checks the independent dataset keys,
stream identifiers, calibration counts, coverage indicators, CV choices and
reference quantiles, then rebuilds the five tables. `tables` performs the same
numerical reconstruction without the manifest check. The LaTeX fragments in
[reference/tables](reference/tables/) match the tables embedded in the article.
All generated results go under `generated/` by default.

| Article | Output | Inputs |
| --- | --- | --- |
| Tables 1 and 2 | `tables/single.tex`, `tables/joint.tex` | Single and joint coefficient simulations |
| Tables 3 and 4 | `tables/mean.tex`, `tables/highd-mean.tex` | Independent scalar evaluation and nested dimensions 50 and 100 |
| Table 5 | `tables/pbc.tex`, `tables/pbc_summary.csv` | Regression bands at 201 grid points |
| Figure 1 | `figures/sampling_transitions.pdf` | [Schematic of the two thresholds](code/sampling_transitions.py) |
| Figures 2 and 3 | `figures/pbc_joint_mean_bands.pdf`, `figures/pbc_vcm_bands.pdf` | Four mean functions and six regression coefficients |
| Figures 4 and 5 | `figures/vcm-estimation-bands.pdf`, `figures/highd-mean-estimation-bands.pdf` | Full-domain Gaussian illustrations |
| Figures 6 and 7 | `figures/pbc_data_illustration.pdf`, `figures/pbc_mean_bands.pdf` | Observation schedule and scalar log-bilirubin sample |

### Simulation results and uncertainty

[paper-summary.csv](reference/paper-summary.csv) and the regenerated
`tables/rebuilt-summary.csv` give full-precision results. Each row represents
one target, sample size, sampling frequency and innovation law. The
`paper_` and `comparator_` columns give the proposed procedure and its
comparator. The comparator fields are empty for the high-dimensional means.

* CP is the fraction of replications covering all target functions at all 51
  equally spaced points in [0.15, 0.85]. Tables display CP as a percentage.
  Its Monte Carlo standard error is sqrt(CP × (1 − CP) / R).
* AW is the average full width over targets and the evaluation grid, then over
  successful replications. Each `AW_MCSE` is the sample standard deviation of
  the replication widths divided by the square root of the valid count.
  Failed fits count as noncoverage and are excluded from AW. All 1,000
  replications contributed in every reported setting.
* The 90 cells use 72,000 independent datasets. Each of the four experiments
  uses 18,000 datasets. The 50- and 100-dimensional targets share data and
  multipliers. Comparators within a cell use paired data. The CV frequencies
  in `cv_count_0` through `cv_count_6` correspond to increasing bandwidths.
* [replications.jsonl.gz](reference/replications.jsonl.gz) contains one JSON
  record per dataset, keyed by `scenario, n, m, law, rep`. It retains the
  comparator and proposed statistics, critical values, widths and fit status.
  Coefficient records include all seven CV losses and the selected index.

### Refit and replay

```bash
python reproduce.py replay --workers 2
python reproduce.py replay --all-cells --workers 4
python reproduce.py figures --regenerate-simulations --output generated/refit-figures
python reproduce.py realdata
```

The two replay commands check the first replication of 12 small designs
or all 72 independent design groups. Coverage indicators and discrete
selections must match. Numerical comparisons use relative tolerance 5e-7
and absolute tolerance 5e-8. The illustration command regenerates the
selected Gaussian datasets, including the multiplier maxima. Figures 4 and
5 use 51 points on [0, 1]. Their examples are the first qualifying replications
in a fixed order, with a graphical check at 1,001 points. The 100-dimensional
band is calibrated over all coordinates even though the plot displays three.

`realdata` refits all three analyses using [the included PBC snapshot](data/).
It reproduces the 10,000-draw calibrations, checks the stored curves, writes
four PBC figures and Table 5, and generates `realdata/comparison-data-audit.json`
and `realdata/pbc_endpoint_diagnostic.csv`. The joint means and regression
use 1,741 complete visits. The scalar mean uses 1,790 visits. All include
312 patients within 3,000 days. The regression uses the same bandwidth for
both fits. Figure 3 uses the normalized CLZ standard error in equation (E.1).
Table 5 also reports the raw-moment calculation with a separate density
estimate. The endpoint diagnostic varies the standard error with the other
fitted quantities fixed.

### Run the Monte Carlo study from seeds

```bash
python reproduce.py simulate --reps 2 --n 200 --m 5 --laws normal --workers 2 --output generated/smoke
python reproduce.py simulate --reps 1000 --workers 8 --output generated/full
python reproduce.py calibrate-clz --draws 200000 --workers 8
```

The full simulation writes per-replication JSON lines, a summary CSV and the
four simulation tables. It uses the retained calibration bank. The independent
calibration command recomputes and checks all 84 quantiles using chunks of
1,000 draws. Full runs are computationally intensive. Interrupted simulations
resume in the same output directory only when their configuration and source
hashes match. Use separate directories for different runs.

The local linear fits use all observations on [0, 1]. Subject multipliers are
shared across visits and coordinates. The coefficient and scalar bands use
2,000 draws and the high-dimensional means use 1,000. For the three innovation
laws, the order is Gaussian, variance-one Laplace and standardized chi-square
with five degrees of freedom. The zero-based replication index runs from
0 through 999.

| Experiment | NumPy SeedSequence entropy | Child streams |
| --- | --- | --- |
| Coefficients | `[20261018, 771211, 2, n, m, p, law_index, rep]` | data, multipliers, reference |
| Scalar evaluation | `[20261018, 771211, 3, n, m, 1, law_index, rep]` | data, multipliers, spline calibration |
| High-dimensional means | `[20261018, 184700, n, m, law_index, rep]` | times, common innovation, coordinate innovations, multipliers |

### Bandwidth records

The proposed bandwidth is c times
`max(n**(-1/4), (n*mH)**(-1/5)) / sqrt(1+log(n))`.
For m = 5, 20 and 80 the single-coefficient constants are 1.25, 0.8 and 0.65.
The joint constants are 1.5, 1.25 and 0.65. Both mean experiments use c = 1.

[Coefficient pilot records](reference/bandwidth/coefficient-pilot.csv) give
coverage counts and widths for the six candidates using 300 Gaussian datasets
per sample size and 1,000 multipliers. This reconstruction uses stage 1 as an
assumed pilot stream because the original pilot log was unavailable.
[Scalar sensitivity records](reference/bandwidth/scalar-sensitivity.csv) use
18,000 separate stage 2 datasets with p = 1. The two computations are excluded
from the formal evaluation. Neither command changes the constants used in
the reported simulations.

```bash
python reproduce.py bandwidths --reps 2 --workers 2 --output generated/bandwidth-smoke
python reproduce.py bandwidths --workers 4
```

The short run checks execution. Omitting `--reps` restores the full studies and
checks the resulting counts and widths against the reference CSVs.

Following [Cao, Liu and Zhou (2018), Section 4](https://doi.org/10.3150/17-BEJ952),
the CLZ leave-one-subject-out search uses the interval (0.06, 0.09).
Our implementation evaluates seven equally spaced candidates from 0.0601
to 0.0899. The upper candidate was selected in 33,822 of 36,000 coefficient
replications (93.95%). The selected bandwidth is used for the fit, residuals
and both moments. The main comparison uses [density-normalized moments](code/normalized_clz.py).
The scalar comparator uses cubic B-splines with BIC selection and subject scores.

The [PBC reference summaries](reference/pbc/) give the visit counts, the 18
method-by-coefficient comparisons in Table 5 and the endpoint calculations.
The [validation report](VALIDATION.json) distinguishes checks performed from
retained records from fresh seed replays and model refits.

[Validation scope](VALIDATION.json) · [Provenance](reference/PROVENANCE.json) ·
[Source hashes](MANIFEST.json) · [MIT license](LICENSE) ·
[PBC documentation](https://stat.ethz.ch/R-manual/R-devel/library/survival/html/pbcseq.html)
