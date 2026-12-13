# Simultaneous confidence bands for functional varying-coefficient models

The [reproduction package](reproducibility/README.md) contains the code, public
PBC data, random streams and retained results for all five tables and seven
figures. It runs independently of the other directories in this repository.

```bash
cd reproducibility
python -m pip install -r requirements-lock.txt
python reproduce.py check
python reproduce.py figures
```

The first check rebuilds Tables 1–4 from 72,000 simulated datasets and Table 5
from the PBC regression bands. The figures command draws the sampling diagram
and all six empirical figures. Outputs are written to `reproducibility/generated/`.

| Paper results | Files |
| --- | --- |
| Tables 1–4, including Monte Carlo standard errors for average width | [90 simulation cells](reproducibility/reference/paper-summary.csv) |
| Bandwidth studies | [Coefficient pilot reconstruction](reproducibility/reference/bandwidth/coefficient-pilot.csv) and [scalar sensitivity](reproducibility/reference/bandwidth/scalar-sensitivity.csv) |
| Table 5 and PBC regression diagnostics | [LaTeX table](reproducibility/reference/tables/pbc.tex) and [implementation](reproducibility/code/pbc_results.py) |
| Figure 1 | [Sampling thresholds](reproducibility/code/sampling_transitions.py) |
| Figures 2–7 | [Plotting inputs](reproducibility/reference/plotdata/) and [drawing code](reproducibility/code/plotting.py) |

The [detailed instructions](reproducibility/README.md) also cover refitting the
PBC models, regenerating simulation illustrations and running the Monte Carlo
study from seeds.

The top-level `manuscript/`, `results/`, `simulations/`, `scb/`, `comparators/`,
`realdata/`, `data/`, `tests/` and earlier [documentation](docs/legacy_implementation_README.md)
are historical material. Use the code, data and dependency specifications
inside `reproducibility/` for the current article.

[MIT license](LICENSE) · [Data provenance and upstream notice](reproducibility/data/)
