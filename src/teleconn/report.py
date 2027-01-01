"""Tables and figures written to outputs/."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from teleconn import scores, truth
from teleconn.ensembles import MODELS
from teleconn.records import RECORDS, TREATMENTS
from teleconn.regions import NAMES
from teleconn.trials import KINDS, METHODS

INK, MUTED, GRID, BLUE = "#191919", "#666666", "#e6e6e6", "#257de0"
STYLE = {"font.size": 10, "text.color": INK, "xtick.color": MUTED, "ytick.color": INK}
PANELS = [
    ("ENSO", "CESM2", "El Niño, CESM2"),
    ("ENSO", "IPSL-CM6A-LR", "El Niño, IPSL"),
    ("Atlantic", "IPSL-CM6A-LR", "Warm Atlantic, IPSL"),
    ("Atlantic", "EC-Earth3", "Warm Atlantic, EC-Earth3"),
]
PLACEBO_DRAWS = 1000


def truth_report(data: Path, outputs: Path) -> None:
    """Run Experiment 2, write its table and figure, and print the go/no-go decision."""
    outputs.mkdir(exist_ok=True)
    effects = pd.concat(
        [truth.enso_effects(data, model) for model in ("CESM2", "IPSL-CM6A-LR")]
        + [truth.atlantic_effects(data, model) for model in ("IPSL-CM6A-LR", "EC-Earth3")]
    )
    order = ["link", "model", "season", "target", "effect", "low", "high", "p", "label", "physical"]
    effects[order].to_csv(outputs / "truth.csv", index=False, float_format="%.4g")
    with pd.option_context("display.width", 150, "display.max_rows", None):
        print(effects[order].round(3).to_string(index=False))

    print("\nPlacebo: share of repeats that report a link where none exists")
    rng = np.random.default_rng(0)
    for link, model, _ in PANELS:
        repeat = truth.enso_placebo if link == "ENSO" else truth.atlantic_placebo
        labels = repeat(data, model, PLACEBO_DRAWS, rng) == "present"
        print(f"{link:9s} {model:13s} in any region {labels.any(1).mean():.1%}")

    print("\nGo/no-go")
    checks = truth.decide(effects)
    for check, passed in checks.items():
        print(f"{'yes' if passed else 'NO ':3s} {check}")
    print("Decision:", "GO" if all(checks.values()) else "NO-GO")
    truth_figure(effects, outputs / "truth.png")


def truth_figure(effects: pd.DataFrame, path: Path) -> None:
    """Winter effects by region with 95% intervals. Filled markers are links labelled present."""
    winter = effects[effects.season == "winter"]
    with plt.rc_context(STYLE):
        figure, axes = plt.subplots(1, 4, figsize=(12, 4.6), sharey=True, sharex=True)
        for ax, (link, model, title) in zip(axes, PANELS, strict=True):
            rows = winter[(winter.link == link) & (winter.model == model)].set_index("target")
            ax.axvspan(-truth.NEGLIGIBLE, truth.NEGLIGIBLE, color="#f2f2f2", lw=0)
            ax.axvline(0, color=MUTED, lw=1)
            for height, region in enumerate(reversed(NAMES)):
                if region not in rows.index:
                    ax.text(0, height, "too little variability", ha="center", va="center",
                            color=MUTED, fontsize=8, backgroundcolor="white")  # fmt: skip
                    continue
                row = rows.loc[region]
                ax.plot([row.low, row.high], [height, height], color=BLUE, lw=2)
                fill = BLUE if row.label == "present" else "white"
                ax.plot(row.effect, height, "o", ms=8, mfc=fill, mec=BLUE, mew=2)
            ax.set_title(title, loc="left", fontsize=11, fontweight="bold")
            ax.set_yticks(range(len(NAMES)), reversed(NAMES))
            ax.tick_params(length=0)
            ax.grid(axis="x", color=GRID, lw=1)
            ax.set_axisbelow(True)
            for side in ("top", "right", "left"):
                ax.spines[side].set_visible(False)
            ax.spines["bottom"].set_color(GRID)
        figure.supxlabel(
            "Change in January–March ice area, in standard deviations, per standard deviation "
            "of the driver\nFilled: link present. Open: not established. Bars: 95% intervals. "
            "Grey band: negligible.",
            fontsize=9, color=MUTED,
        )  # fmt: skip
        figure.tight_layout()
        figure.savefig(path, dpi=200, facecolor="white")
        plt.close(figure)


TREATMENT_LABELS = ["None", "Trend", "Global\ntemp.", "Same, no\nEl Niño", "Ideal"]
ACCEPTABLE = 0.075


def trials_report(data: Path, outputs: Path) -> None:
    """Score every model that has trials; write rates.csv, recovery.csv and figures."""
    rates, recovered = [], []
    for model in ("CESM2", *MODELS):
        known = scores.known_truth(data, model)
        every = scores.open_trials(outputs, model, "same", "45")
        if every is None:
            continue
        runs = every.sizes["draw"]  # This record uses each simulation once.
        for record in RECORDS:
            for kind in KINDS:
                count = 10 if kind == "imposed" else runs
                rates.append(scores.group_rates(outputs, model, kind, record, count))
            recovered.append(scores.recovery(outputs, model, record, runs, known))
    rates, recovered = pd.concat(rates), pd.concat(recovered)
    rates.to_csv(outputs / "rates.csv", index=False, float_format="%.4g")
    recovered.to_csv(outputs / "recovery.csv", index=False, float_format="%.4g")
    for model, table in rates.groupby("model", sort=False):
        false_alarm_figure(table, outputs / f"false_alarms_{model}.png")
    for model, table in recovered[recovered.label == "present"].groupby("model", sort=False):
        recovery_figure(table, outputs / f"recovery_{model}.png")


def false_alarm_figure(rates: pd.DataFrame, path: Path) -> None:
    """False-alarm rates of 45-year records by method and warming treatment."""
    cross = rates[(rates.kind == "cross") & (rates.record == "45")]
    panels = {"El Nino": "El Niño", "Atlantic": "Atlantic", "NAO": "NAO"}
    ramp = LinearSegmentedColormap.from_list("blue", ["#ffffff", "#257de0", "#0c3f7d"])
    with plt.rc_context(STYLE):
        figure, axes = plt.subplots(2, 3, figsize=(11, 7.4), sharex=True, sharey=True)
        for column, (name, title) in enumerate(panels.items()):
            for ax, link, text in (
                (axes[0, column], f"{name} -> ice", f"{title} → ice"),
                (axes[1, column], f"ice -> {name}", f"Ice → {title}"),
            ):
                table = cross[cross.group == link].pivot_table(
                    index="method", columns="treatment", values="rate"
                )
                share = table.loc[METHODS[:-1], list(TREATMENTS)].values
                ax.imshow(np.where(share > ACCEPTABLE, share, 0), cmap=ramp, vmin=0, vmax=1,
                          aspect="auto")  # fmt: skip
                for (row, place), value in np.ndenumerate(share):
                    bad = value > ACCEPTABLE
                    color = "white" if value > 0.45 else INK if bad else MUTED
                    ax.text(place, row, f"{100 * value:.0f}", ha="center", va="center",
                            color=color, fontweight="bold" if bad else None)  # fmt: skip
                ax.set_title(text, loc="left", fontsize=11, fontweight="bold")
                ax.set_xticks(range(len(TREATMENTS)), TREATMENT_LABELS, fontsize=8)
                ax.set_yticks(range(len(METHODS) - 1), METHODS[:-1])
                ax.set_xticks(np.arange(len(TREATMENTS) + 1) - 0.5, minor=True)
                ax.set_yticks(np.arange(len(METHODS)) - 0.5, minor=True)
                ax.grid(which="minor", color="white", lw=2)
                ax.tick_params(which="both", length=0)
                ax.spines[:].set_visible(False)
        figure.supxlabel(
            "Percent of unrelated pairs in which a link is reported. Columns: how warming was "
            "handled.\nAbout 5 is expected. Shaded: above 7.5.",
            fontsize=9, color=MUTED,
        )  # fmt: skip
        figure.tight_layout()
        figure.savefig(path, dpi=200, facecolor="white")
        plt.close(figure)


def recovery_figure(present: pd.DataFrame, path: Path, treatment: str = "ideal") -> None:
    """Hit and false-alarm rates against record length, for links known to exist."""
    table = present[(present.treatment == treatment) & (present.record != "45 early")]
    years = {r: RECORDS[r].winters * RECORDS[r].simulations for r in RECORDS}
    table = table.assign(years=table.record.map(years)).sort_values("years")
    links = table.groupby(["driver", "target"]).effect.first().abs().sort_values()[::-1].index
    methods = METHODS[:-1]
    with plt.rc_context(STYLE):
        size = (2 * len(methods), 1.7 * len(links) + 1)
        figure, axes = plt.subplots(
            len(links), len(methods), figsize=size, sharex=True, sharey=True, squeeze=False
        )
        for row, (driver, target) in zip(axes, links, strict=True):
            link = table[(table.driver == driver) & (table.target == target)]
            for ax, method in zip(row, methods, strict=True):
                one = link[link.method == method]
                ax.axhline(80, color=GRID, lw=1)
                ax.plot(one.years, 100 * one.false_alarm, color="#f47230", lw=2, ls="--")
                ax.plot(one.years, 100 * one.hit, color=BLUE, lw=2)
                ax.set_xscale("log")
                ax.set_xticks([45, 150, 600], ["45", "150", "600"])
                ax.set_xticks([], minor=True)
                ax.set_ylim(-3, 103)
                ax.set_yticks([0, 50, 80, 100])
                ax.tick_params(length=0, colors=MUTED)
                ax.spines[["top", "right", "left"]].set_visible(False)
                ax.spines["bottom"].set_color(GRID)
            name = {"npi": "N. Pacific\npressure"}.get(target, target.replace("-", "–\n"))
            effect = link.effect.iloc[0]
            row[0].set_ylabel(f"{scores.NAMES[driver].replace('Nino', 'Niño')} →\n{name}\n"
                              f"({effect:+.2f} SD)", color=INK)  # fmt: skip
        for ax, method in zip(axes[0], methods, strict=True):
            ax.set_title(method.replace(", ", ",\n").replace(" c", "\nc", 1), fontsize=9.5)
        figure.supxlabel(
            "Years of data.   Solid blue: link found, with the right sign where the method gives "
            "one (%).   Dashed orange: false alarms for the same link (%).",
            fontsize=9, color=MUTED,
        )  # fmt: skip
        figure.tight_layout()
        figure.savefig(path, dpi=200, facecolor="white")
        plt.close(figure)
