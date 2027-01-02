"""Check made after Experiments 1 and 3: how far persistence explains the false alarms.

The correlation test counts every winter as independent. This repeats the lagged regression with
fewer independent winters where both series change slowly.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from teleconn.ensembles import MODELS
from teleconn.records import RECORDS, cut
from teleconn.scores import THRESHOLD, open_trials
from teleconn.trials import AUTUMN, WINTER, load

KINDS = {"cross": "false_alarm", "same": "found"}
DRIVERS = ("nino34", "amv")
SINGLE = [name for name, record in RECORDS.items() if record.simulations == 1]


def corrected_test(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """p-value of the correlation of x and y (..., winters), allowing for persistence.

    The number of independent winters follows from the autocorrelation at lag 1 of both series
    (Bretherton et al., 1999). It is never more than the number of winters.
    """
    x, y = (v - v.mean(-1, keepdims=True) for v in (x, y))
    r = (x * y).sum(-1) / np.sqrt((x**2).sum(-1) * (y**2).sum(-1))
    memory = np.ones(r.shape)
    for v in (x, y):
        memory = memory * (v[..., 1:] * v[..., :-1]).sum(-1) / (v**2).sum(-1)
    winters = x.shape[-1] * np.minimum((1 - memory) / (1 + memory), 1)
    freedom = np.maximum(winters - 2, 1)
    return 2 * stats.t.sf(abs(r) * np.sqrt(freedom / (1 - r**2)), freedom)


def persistence_report(data: Path, outputs: Path) -> None:
    """Write persistence.csv: share of records with a link, by the usual and corrected test."""
    tables = []
    for model in ("CESM2", *MODELS):
        free, _, targets = load(data, model)
        at = [free.variables.index(name) for name in targets[1:]]  # Without pressure.
        for record in SINGLE:
            for kind, column in KINDS.items():
                trials = open_trials(outputs, model, kind, record)
                runs = list(zip(trials.index_run.values, trials.other_run.values, strict=True))
                for treatment in ("trend", "ideal"):
                    rows = np.array([cut(free, RECORDS[record], treatment, *r) for r in runs])
                    ice = rows[..., WINTER][:, at]
                    for driver in DRIVERS:
                        x = rows[..., AUTUMN][:, [free.variables.index(driver)]]
                        link = (trials.driver == driver) & trials.target.isin(targets[1:])
                        place = {"treatment": treatment, "method": "lagged regression"}
                        usual = trials.p.sel(place)[:, link].values < THRESHOLD
                        fixed = corrected_test(x, ice) < THRESHOLD
                        for test, hits in (("usual", usual), ("corrected", fixed)):
                            tables.append(pd.DataFrame({
                                "model": model, "record": record, "treatment": treatment,
                                "driver": driver, "target": targets[1:], "test": test,
                                "measure": column, "share": hits.mean(0),
                            }))  # fmt: skip
    keys = ["model", "record", "treatment", "driver", "target", "test"]
    table = pd.concat(tables).pivot_table(index=keys, columns="measure", values="share", sort=False)
    table.to_csv(outputs / "persistence.csv", float_format="%.4g")
