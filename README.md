# causal-teleconnections

Can causal inference methods detect climate teleconnections from a short observational record?

Causal methods are widely used to claim that one part of the climate drives another, for
example that El Niño changes Arctic sea ice. This project tests those methods where the answer
is known: climate-model experiments in which one component was changed on purpose. Methods that
pass are then applied to observations.

- [docs/research_plan.md](docs/research_plan.md): motivation, questions and experiments
- [docs/pilot.md](docs/pilot.md): pilot results behind the plan, and their limits
- [docs/go_no_go.md](docs/go_no_go.md): what the model experiments say the true effects are
- [docs/experiments_1_3.md](docs/experiments_1_3.md): how often each method is wrong, and how much data it needs
- [docs/ice_to_nao.md](docs/ice_to_nao.md): what the ice does to the NAO, and what the methods say
- [docs/why_methods_fail.md](docs/why_methods_fail.md): what causes the errors, and how to avoid some of them
- [docs/real_world.md](docs/real_world.md): which published claims survive in the observations

**Status:** Experiments 1 to 5 done. Next: the paper.

## Install

Python 3.13 in its own conda environment. In Anaconda Navigator: **Environments > Create**, name
it `causal-tele`, choose Python 3.13, then **Open Terminal**. Or from any conda prompt:

```powershell
conda create -n causal-tele python=3.13 pip
conda activate causal-tele
python -m pip install -e ".[dev]"
```

Versions are pinned in `pyproject.toml`.

## Data

Run from the repository root. Only the file list and the observed series are tracked.

```powershell
teleconn download                      # intervention experiments, 15.7 GB
teleconn ensemble                      # free-running simulations, about 2 GB
teleconn ensemble --recent             # the same for 2015-2026, needed for Experiment 5
teleconn observe                       # observed ice, ocean temperature and pressure, 0.4 GB
teleconn status
```

The download and ensemble commands can be stopped and run again: they continue where they left off.

| Folder | Content | Source |
|---|---|---|
| `raw/cesm2_pacemaker` | 10 CESM2 runs with imposed (observed) tropical Pacific temperatures, 1930–2014 | [NCAR GDEX d651068](https://gdex.ucar.edu/datasets/d651068/) |
| `raw/ipsl_pacemaker` | 10 IPSL runs of the same kind, 1920–2014 | CMIP6 DCPP (ESGF) |
| `raw/ipsl_atlantic` | 50 warm and 50 cold North Atlantic runs, 10 years each | CMIP6 DCPP (ESGF) |
| `raw/ecearth_atlantic` | 32 warm and 32 cold runs of the same kind, EC-Earth3 | CMIP6 DCPP (ESGF) |
| `raw/ice_removal_*` | 3,595 one-year runs of five models with today's, reduced or pre-industrial Arctic ice, and the ice fields imposed | CMIP6 PAMIP (ESGF) |
| `ensembles/CESM2` | 50 free-running simulations, 1920–2014 | [CESM2 Large Ensemble](https://registry.opendata.aws/ncar-cesm2-lens/) |
| `ensembles/...` | The same from IPSL-CM6A-LR (32), EC-Earth3 (22), CanESM5 (40), MIROC6 (50) and CNRM-CM6-1 (21) | CMIP6 (Google Cloud) |

Ensemble files hold monthly Arctic sea ice, cell areas and climate indices. ESGF downloads are
checked against published checksums. NCAR publishes none, so those are checked by size.

**CESM2 pacemaker files stamp each month at its end:** `1930-02-01` is January 1930.

## Analyses

```powershell
teleconn series   # reduce all simulations to regional series in data/series/
teleconn truth    # Experiment 2: table, figure and go/no-go decision in outputs/
teleconn trials CESM2   # Experiments 1 and 3: every method on many records, 40-85 minutes per model
teleconn scores         # their error rates: tables and figures in outputs/
teleconn persistence    # check of the false alarms caused by slow variability
teleconn ice            # effect of sea ice on the NAO, and which methods report it
teleconn why            # Experiment 4: what causes the errors, about 45 minutes
teleconn verdicts       # Experiment 5: published claims in the observations, about 12 minutes
```

## Develop

```powershell
ruff check . ; ruff format . ; pytest
```
