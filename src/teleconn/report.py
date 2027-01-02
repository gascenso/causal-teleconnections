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
ORANGE, AQUA = "#f47230", "#00b894"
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
ROWS = METHODS[:-1]  # PCMCI+ with direction ignored is given in the tables only.
RAMP = LinearSegmentedColormap.from_list("blue", ["#ffffff", "#257de0", "#0c3f7d"])
ACCEPTABLE = 0.075


def years(record: str) -> int:
    return RECORDS[record].winters * RECORDS[record].simulations


def trials_report(data: Path, outputs: Path) -> None:
    """Score every model that has trials; write rates.csv, recovery.csv, years.csv and figures."""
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
    present = recovered[recovered.label == "present"]
    keys = ["model", "driver", "target", "effect", "treatment", "method"]
    needed = present.groupby(keys, sort=False)[["record", "hit"]].apply(scores.years_needed)
    needed = needed.rename("years").reset_index()
    for name, table in {"rates": rates, "recovery": recovered, "years": needed}.items():
        table.to_csv(outputs / f"{name}.csv", index=False, float_format="%.4g")
    for model, table in rates.groupby("model", sort=False):
        false_alarm_figure(table, outputs / f"false_alarms_{model}.png")
    false_alarm_figure(rates, outputs / "false_alarms.png")
    length_figure(rates, outputs / "false_alarms_by_length.png")
    for model, table in present.groupby("model", sort=False):
        recovery_figure(table, outputs / f"recovery_{model}.png")
    summary_figure(present, needed, outputs / "recovery.png")


def heat_map(ax, shade: np.ndarray, texts: np.ndarray, strong: np.ndarray) -> None:
    """Shaded cells with a number in each. `strong` cells are bold, the others grey."""
    ax.imshow(np.where(strong, shade, 0), cmap=RAMP, vmin=0, vmax=1, aspect="auto")
    for (row, place), text in np.ndenumerate(texts):
        bold = strong[row, place]
        color = "white" if bold and shade[row, place] > 0.45 else INK if bold else MUTED
        ax.text(place, row, text, ha="center", va="center", color=color,
                fontweight="bold" if bold else None)  # fmt: skip
    ax.set_xticks(np.arange(texts.shape[1] + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(texts.shape[0] + 1) - 0.5, minor=True)
    ax.grid(which="minor", color="white", lw=2)
    ax.tick_params(which="both", length=0)
    ax.spines[:].set_visible(False)


def finish(figure, path: Path, caption: str) -> None:
    figure.supxlabel(caption, fontsize=9, color=MUTED)
    figure.tight_layout()
    figure.savefig(path, dpi=200, facecolor="white")
    plt.close(figure)


def false_alarm_figure(rates: pd.DataFrame, path: Path) -> None:
    """False-alarm rates of 45-year records by method and treatment; the median over models."""
    cross = rates[(rates.kind == "cross") & (rates.record == "45")]
    models = cross.model.nunique()
    panels = {"El Nino": "El Niño", "Atlantic": "Atlantic", "NAO": "NAO"}
    with plt.rc_context(STYLE):
        figure, axes = plt.subplots(2, 3, figsize=(11, 7.4), sharex=True, sharey=True)
        for column, (name, title) in enumerate(panels.items()):
            for ax, link, text in (
                (axes[0, column], f"{name} -> ice", f"{title} → ice"),
                (axes[1, column], f"ice -> {name}", f"Ice → {title}"),
            ):
                table = cross[cross.group == link].pivot_table(
                    index="method", columns="treatment", values="rate", aggfunc="median"
                )
                share = table.loc[ROWS, list(TREATMENTS)].values
                texts = np.array([[f"{100 * v:.0f}" for v in row] for row in share])
                heat_map(ax, share, texts, share > ACCEPTABLE)
                ax.set_title(text, loc="left", fontsize=11, fontweight="bold")
                ax.set_xticks(range(len(TREATMENTS)), TREATMENT_LABELS, fontsize=8)
                ax.set_yticks(range(len(ROWS)), ROWS)
        finish(figure, path,
               "Percent of unrelated pairs in which a link is reported, with 45 years of data"
               f"{f' (median of {models} models)' if models > 1 else ''}. Columns: how warming "
               "was handled.\nAbout 5 is expected. Shaded: above 7.5.")  # fmt: skip


def length_figure(rates: pd.DataFrame, path: Path, treatment: str = "trend") -> None:
    """False-alarm rates against record length, one line per model."""
    table = rates[(rates.kind == "cross") & (rates.treatment == treatment)]
    table = table[table.record != "45 early"]
    table = table.assign(years=table.record.map(years)).sort_values("years")
    groups = {
        "El Nino -> ice": "El Niño →\nice",
        "Atlantic -> ice": "Atlantic →\nice",
        "ice -> El Nino": "Ice →\nEl Niño",
        "ice -> Atlantic": "Ice →\nAtlantic",
    }
    with plt.rc_context(STYLE):
        figure, axes = plt.subplots(
            len(groups), len(ROWS), figsize=(2 * len(ROWS), 7.6), sharex=True, sharey=True
        )
        for row, (group, name) in zip(axes, groups.items(), strict=True):
            for ax, method in zip(row, ROWS, strict=True):
                one = table[(table.group == group) & (table.method == method)]
                wide = 100 * one.pivot_table(index="years", columns="model", values="rate")
                ax.axhline(5, color=MUTED, lw=1, ls=":")
                ax.plot(wide.index, wide, color="#a9cdf5", lw=1.2)
                ax.plot(wide.index, wide.median(axis=1), color=BLUE, lw=2.4)
                length_axis(ax)
                ax.set_yticks([0, 50, 100])
            row[0].set_ylabel(name, color=INK)
        method_titles(axes[0])
        finish(figure, path,
               "Years of data. False alarms (%) after removing a linear trend. Thin: each model. "
               "Thick: their median. Dotted: the expected 5%.")  # fmt: skip


def length_axis(ax) -> None:
    ax.set_xscale("log")
    ax.set_xticks([45, 150, 600], ["45", "150", "600"])
    ax.set_xticks([], minor=True)
    ax.set_ylim(-3, 103)
    ax.tick_params(length=0, colors=MUTED)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(GRID)


def method_titles(axes) -> None:
    for ax, method in zip(axes, ROWS, strict=True):
        ax.set_title(method.replace(", ", ",\n").replace(" c", "\nc", 1), fontsize=9.5)


def link_name(driver: str, target: str, effect: float) -> str:
    name = {"npi": "N. Pacific\npressure"}.get(target, target.replace("-", "–\n"))
    source = scores.NAMES[driver].replace("Nino", "Niño")
    return f"{source} →\n{name}\n({effect:+.2f} SD)".replace("-", "−")


def summary_figure(present: pd.DataFrame, needed: pd.DataFrame, path: Path) -> None:
    """Hit rate with 45 years, and years needed for 80%, for every link known to exist."""
    keys = ["model", "driver", "target", "effect"]
    hits = present[(present.record == "45") & (present.treatment == "ideal")]
    needed = needed[needed.treatment == "ideal"]
    links = hits[keys].drop_duplicates()
    order = {model: i for i, model in enumerate(links.model.unique())}
    links = links.sort_values("effect", key=abs, ascending=False)
    links = links.sort_values("model", key=lambda m: m.map(order), kind="stable")
    columns = pd.MultiIndex.from_frame(links)
    every = present[(present.treatment == "ideal") & (present.record != "45 early")]
    hit, false, usual, length = (
        t.pivot_table(index="method", columns=keys, values=v).loc[ROWS, columns].values
        for t, v in (
            (hits, "hit"),
            (hits, "false_alarm"),
            (every, "false_alarm"),
            (needed.replace(np.inf, 1e9), "years"),
        )
    )
    labels = [link_name(r.driver, r.target, r.effect) for r in links.itertuples()]
    with plt.rc_context(STYLE):
        size = (1.15 * len(links) + 2.6, 8.2)
        figure, axes = plt.subplots(2, 1, figsize=size, sharex=True)
        texts = [
            f"{100 * h:.0f} / {100 * f:.0f}" for h, f in zip(hit.flat, false.flat, strict=True)
        ]
        gain = hit - false
        heat_map(axes[0], gain, np.reshape(texts, hit.shape), gain >= 0.2)
        texts = [
            (">1,500" if v > 1e4 else "≤45" if v <= 45 else f"{v:,.0f}")
            + ("*" if u > ACCEPTABLE else "")
            for v, u in zip(length.flat, usual.flat, strict=True)
        ]
        ease = 1 - np.log(length / 45) / np.log(1500 / 45)
        heat_map(axes[1], ease.clip(0.02), np.reshape(texts, hit.shape), length < 1e4)
        for ax, title in zip(
            axes,
            (
                "With 45 years of data: links found / false alarms for the same link (%)",
                "Years of data needed to find the link in 80% of records",
            ),
            strict=True,
        ):
            ax.set_title(title, loc="left", fontsize=11, fontweight="bold", pad=22)
            ax.set_yticks(range(len(ROWS)), ROWS)
            ax.set_xticks(range(len(links)), labels, fontsize=8)
            for model in order:
                places = np.flatnonzero(links.model == model)
                ax.text(places[0] - 0.45, -0.62, model, color=MUTED, fontsize=9, va="bottom")
                if places[0]:
                    ax.axvline(places[0] - 0.5, color=MUTED, lw=1)
        finish(figure, path,
               "Links that the intervention experiments show to exist, with warming removed "
               "perfectly. Top: shaded by the difference.\n*: false alarms for this link average "
               "above 7.5% over all record lengths.")  # fmt: skip


def recovery_figure(present: pd.DataFrame, path: Path, treatment: str = "ideal") -> None:
    """Hit and false-alarm rates against record length, for links known to exist."""
    table = present[(present.treatment == treatment) & (present.record != "45 early")]
    table = table.assign(years=table.record.map(years)).sort_values("years")
    links = table.groupby(["driver", "target"]).effect.first().abs().sort_values()[::-1].index
    with plt.rc_context(STYLE):
        size = (2 * len(ROWS), 1.7 * len(links) + 1)
        figure, axes = plt.subplots(
            len(links), len(ROWS), figsize=size, sharex=True, sharey=True, squeeze=False
        )
        for row, (driver, target) in zip(axes, links, strict=True):
            link = table[(table.driver == driver) & (table.target == target)]
            for ax, method in zip(row, ROWS, strict=True):
                one = link[link.method == method]
                ax.axhline(80, color=GRID, lw=1)
                ax.plot(one.years, 100 * one.false_alarm, color=ORANGE, lw=2, ls="--")
                ax.plot(one.years, 100 * one.hit, color=BLUE, lw=2)
                length_axis(ax)
                ax.set_yticks([0, 50, 80, 100])
            row[0].set_ylabel(link_name(driver, target, link.effect.iloc[0]), color=INK)
        method_titles(axes[0])
        finish(figure, path,
               "Years of data.   Solid blue: link found, with the right sign where the method "
               "gives one (%).   Dashed orange: false alarms for the same link (%).")  # fmt: skip


def ice_figure(effects: pd.DataFrame, regressions: pd.DataFrame, path: Path) -> None:
    """Effect of autumn ice on the winter NAO: experiments against regression, by model."""
    lagged, controlled = "lagged regression", "Granger, El Nino and Atlantic controlled"
    names = [
        "Ice-removal experiments",
        "Lagged regression",
        "Regression with El Niño, the Atlantic and the autumn NAO controlled",
    ]
    tables = [
        effects[effects.scale == "autumn"],
        regressions[regressions.estimate == lagged],
        regressions[regressions.estimate == controlled],
    ]
    looks = [(0.24, "o", BLUE, BLUE), (0, "s", ORANGE, ORANGE), (-0.24, "s", ORANGE, "white")]
    panels = {"Whole Arctic": "Whole Arctic ice → NAO", "Barents-Kara": "Barents–Kara ice → NAO"}
    models = list(dict.fromkeys(effects.model))
    with plt.rc_context(STYLE):
        figure, axes = plt.subplots(1, 2, figsize=(10.5, 5.4), sharex=True, sharey=True)
        for ax, (driver, title) in zip(axes, panels.items(), strict=True):
            ax.axvspan(-truth.NEGLIGIBLE, truth.NEGLIGIBLE, color="#f2f2f2", lw=0)
            ax.axvline(0, color=MUTED, lw=1)
            ax.axhline(0.5, color=GRID, lw=1)
            for name, table, (shift, marker, edge, fill) in zip(names, tables, looks, strict=True):
                rows = table[table.driver == driver].set_index("model")
                for place, model in enumerate(reversed(models)):
                    if model not in rows.index:
                        if shift == 0:
                            ax.text(0, place, "no such experiment", ha="center", va="center",
                                    color=MUTED, fontsize=8, backgroundcolor="#f2f2f2")  # fmt: skip
                        continue
                    row, height = rows.loc[model], place + shift
                    ax.plot([row.low, row.high], [height, height], color=edge, lw=2)
                    ax.plot(row.effect, height, marker, ms=7, mfc=fill, mec=edge, mew=1.8,
                            label=name if model == "average" else None)  # fmt: skip
            ax.set_title(title, loc="left", fontsize=11, fontweight="bold")
            ax.set_yticks(
                range(len(models)), [m.replace("average", "Average") for m in models[::-1]]
            )
            ax.tick_params(length=0)
            ax.grid(axis="x", color=GRID, lw=1)
            ax.set_axisbelow(True)
            ax.spines[["top", "right", "left"]].set_visible(False)
            ax.spines["bottom"].set_color(GRID)
        handles, labels = axes[0].get_legend_handles_labels()
        figure.legend(handles, labels, loc="upper left", ncols=3, frameon=False, fontsize=9)
        figure.supxlabel(
            "Change in the January–March NAO, in standard deviations, per standard deviation of "
            "autumn ice.\nPositive: less ice lowers the NAO. Bars: 95% intervals. "
            "Grey band: negligible.",
            fontsize=9, color=MUTED,
        )  # fmt: skip
        figure.tight_layout(rect=(0, 0, 1, 0.94))
        figure.savefig(path, dpi=200, facecolor="white")
        plt.close(figure)


METHOD_LOOKS = {
    "lagged regression": ("Lagged regression", BLUE),
    "Granger": ("Granger", ORANGE),
    "transfer entropy, compact": ("Transfer entropy, compact", AQUA),
}
CONTROL_LABELS = {
    "linear trend": "Linear trend",
    "own global temperature": "Global temperature",
    "third simulation": "Global temp., other simulation",
    "other models": "Warming curve, other models",
    "own average": "Warming curve, same model",
    "ideal": "Warming removed perfectly",
}


def plain(ax, title: str) -> None:
    ax.set_title(title, loc="left", fontsize=11, fontweight="bold")
    ax.tick_params(length=0)
    ax.grid(axis="both", color=GRID, lw=1)
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)


def why_figure(outputs: Path) -> None:
    """One panel for each cause of error tested by changing one thing."""
    slow, warming, monthly, noise = (
        pd.read_csv(outputs / f"why_{name}.csv", dtype={"record": str})
        for name in ("slow", "warming", "monthly", "many_noise")
    )
    with plt.rc_context(STYLE):
        figure, axes = plt.subplots(2, 2, figsize=(11.5, 8.4))
        (ax, controls), (months, columns) = axes

        rows = slow[(slow.record == "75") & (slow.treatment == "ideal")]
        rows = rows[(rows.group == "Atlantic -> ice") & (rows.method == "lagged regression")]
        rows = 100 * rows.pivot_table(index="model", columns="years_in", values="share")
        rows = rows.sort_values("real")
        places = np.arange(len(rows))
        ax.hlines(places, rows.scrambled, rows.real, color=GRID, lw=3)
        ax.plot(rows.scrambled, places, "o", ms=8, mfc="white", mec=BLUE, mew=2,
                label="Years shuffled")  # fmt: skip
        ax.plot(rows.real, places, "o", ms=8, color=BLUE, label="Real order of years")
        ax.set_yticks(places, rows.index)
        plain(ax, "1. Slow variability: Atlantic → ice")

        rows = warming[(warming.kind == "cross") & (warming.record == "75")]
        rows = rows[rows.method == "lagged regression"]
        rows = rows.groupby(["model", "control", "group"]).share.mean()
        rows = 100 * rows.groupby(["control", "group"]).median().unstack()
        rows = rows.loc[list(CONTROL_LABELS)[::-1]]
        for name, label, color in (("El Nino -> ice", "El Niño → ice", BLUE),
                                   ("Atlantic -> ice", "Atlantic → ice", ORANGE)):  # fmt: skip
            controls.plot(rows[name], places, "o", ms=8, color=color, label=label)
        controls.set_yticks(places, [CONTROL_LABELS[name] for name in rows.index])
        plain(controls, "2. How warming is removed")

        rows = monthly[(monthly.kind == "cross") & (monthly.treatment == "trend")]
        rows = (
            rows[rows.group == "El Nino -> ice"].groupby(["model", "data", "method"]).share.mean()
        )
        rows = 100 * rows.groupby(["data", "method"]).median().unstack()
        for method, (label, color) in METHOD_LOOKS.items():
            values = rows[method].reindex(["seasonal", "winter months", "all months"])
            months.plot(range(3), values, "o-", ms=8, lw=2, color=color, label=label)
        months.set_xticks(range(3), ["Seasonal", "Monthly,\nwinter", "Monthly,\nall year"])
        months.set_xlim(-0.3, 2.3)
        months.set_ylabel("False alarms (%)", color=MUTED)
        plain(months, "3. Monthly data: El Niño → ice")

        rows = noise[noise.record == "45"]
        for method in ("Granger", "transfer entropy, compact"):
            label, color = METHOD_LOOKS[method]
            for model, style in (("CESM2", "-"), ("IPSL-CM6A-LR", "--")):
                line = rows[(rows.method == method) & (rows.model == model)]
                columns.plot(line.noise_columns, 100 * line.share, f"o{style}", ms=6, lw=2,
                             color=color, label=f"{label}, {model}")  # fmt: skip
        columns.set_xlabel("Columns of random noise added as controls", color=MUTED)
        columns.set_ylabel("Real link found (%)", color=MUTED)
        columns.set_xticks([0, 1, 2, 5, 10])
        columns.set_ylim(0, 104)
        plain(columns, "4. Too many variables: El Niño → pressure")

        for panel in (ax, controls):
            panel.axvline(5, color=MUTED, lw=1, ls=":")
            panel.set_xlim(0, None)
            panel.set_xlabel("False alarms (%)", color=MUTED)
        months.axhline(5, color=MUTED, lw=1, ls=":")
        months.set_ylim(0, None)
        for panel in axes.flat:
            panel.legend(frameon=False, fontsize=9, handlelength=3)
        finish(figure, outputs / "why.png",
               "Panels 1 and 2: lagged regression, 75 winters; 2 shows the median over six models. "
               "Panels 3 and 4: 45 winters.\nDotted: the expected 5%.")  # fmt: skip


def right_figure(outputs: Path) -> None:
    """Regression over all free-running winters against the experiments, for every known link."""
    table = pd.read_csv(outputs / "why_causes_links.csv")
    panels = {
        "El Niño → ice and pressure": table.driver == "nino34",
        "Atlantic → ice": table.driver == "amv",
        "Ice → NAO": table.target == "nao",
    }
    with plt.rc_context(STYLE):
        figure, axes = plt.subplots(1, 3, figsize=(12, 4.8))
        for ax, (title, chosen) in zip(axes, panels.items(), strict=True):
            rows = table[chosen]
            for method in ("lagged regression", "Granger"):
                label, color = METHOD_LOOKS[method]
                one = rows[rows.estimate == method]
                ax.errorbar(one.experiment, one.effect, xerr=1.96 * one.experiment_error,
                            yerr=1.96 * one.error, fmt="o", ms=6, color=color, elinewidth=1,
                            alpha=0.85, label=label)  # fmt: skip
            low, high = min(*ax.get_xlim(), *ax.get_ylim()), max(*ax.get_xlim(), *ax.get_ylim())
            ax.plot([low, high], [low, high], color=MUTED, lw=1, zorder=0)
            ax.set_xlim(low, high)
            ax.set_ylim(low, high)
            ax.set_aspect("equal")
            ax.set_xlabel("Experiment", color=MUTED)
            plain(ax, title)
        axes[0].set_ylabel("Regression, all simulated winters", color=MUTED)
        axes[0].legend(frameon=False, fontsize=9)
        finish(figure, outputs / "why_regression.png",
               "Effects in standard deviations per standard deviation of the driver, one point per "
               "link and model, with 95% intervals. On the line: regression is right.")  # fmt: skip


def verdict_figure(links: pd.DataFrame, path: Path) -> None:
    """Calibrated p-values of every claimed link in 45 winters, by method."""
    table = links[(links.record == "45") & (links.claim != "") & (links.claim != "D")]
    common = table[table.removed == "global temperature"]
    table = table[table.removed == "warming curve"]
    order = {"control": 0, "A": 1, "B": 2, "C": 3}
    rows = table[["claim", "driver", "target"]].drop_duplicates()
    rows = rows.sort_values("claim", key=lambda c: c.map(order), kind="stable")
    places = pd.MultiIndex.from_frame(rows[["driver", "target"]])
    keys = {"index": ["driver", "target"], "columns": "method"}
    value, corrected = (
        table.pivot_table(**keys, values=v).loc[places, ROWS].values
        for v in ("calibrated", "corrected")
    )
    usual = common.pivot_table(**keys, values="p").loc[places, ROWS].values < 0.05
    names = {"npi": "North Pacific pressure", "nao": "NAO"}
    drivers = {"nino34": "El Niño", "amv": "Atlantic", "Barents-Kara": "Barents–Kara ice"}
    names |= {name: name.replace("-", "–") for name in NAMES}
    labels = [f"{drivers[a]} → {names[b]}" for a, b in places]
    found = corrected < 0.05
    with plt.rc_context(STYLE):
        figure, ax = plt.subplots(figsize=(11.5, 7.4))
        texts = np.array([["<0.001" if v < 0.0005 else f"{v:.3f}" if v < 0.1 else f"{v:.2f}"
                           for v in row] for row in value])  # fmt: skip
        heat_map(ax, np.where(found, 0.55, 0.0), texts, found)
        across, down = np.nonzero(usual.T)
        ax.plot(across + 0.38, down - 0.3, "o", ms=5, color=ORANGE, clip_on=False)
        ax.set_yticks(range(len(labels)), labels)
        ax.set_xticks(range(len(ROWS)), [m.replace(", ", ",\n").replace(" c", "\nc", 1).replace(
            " r", "\nr", 1).replace(" f", "\nf", 1) for m in ROWS], fontsize=9)  # fmt: skip
        ax.xaxis.tick_top()
        for claim in order:
            first = np.flatnonzero(rows.claim.values == claim)[0]
            if first:
                ax.axhline(first - 0.5, color=MUTED, lw=1)
        finish(figure, path,
               "Calibrated p-values, observed winters 1982–2026, warming removed with a curve from "
               "climate models. Blue: found.\nOrange dot: p < 0.05 by common practice (global "
               "temperature controlled, no calibration).")  # fmt: skip


def strength_figure(scrutiny: pd.DataFrame, simulated: pd.DataFrame, path: Path) -> None:
    """The two observed links that were found, against the same links in the simulations."""
    titles = {
        "Barents-Kara -> NAO": "Barents–Kara ice → NAO",
        "El Nino -> Whole Arctic, next winter": "El Niño → whole Arctic ice, next winter",
    }
    with plt.rc_context(STYLE):
        figure, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharex=True)
        for ax, (link, title) in zip(axes, titles.items(), strict=True):
            values = simulated[simulated.link == link].r
            observed = scrutiny[scrutiny.link == link].set_index("check").r
            ax.hist(values, bins=np.arange(-0.7, 0.71, 0.05), color="#a9cdf5", edgecolor="white")
            top = ax.get_ylim()[1]
            for period, ice, style in (("1982-2026", "satellite", "-"),
                                       ("1952-1981", "HadISST", ":")):  # fmt: skip
                r = observed[f"{period}, {ice}"]
                text = f"Observed,\n{period.replace('-', '–')}"
                ax.plot([r, r], [0, 1.03 * top], color=ORANGE, lw=2.4, ls=style)
                ax.text(r, 1.05 * top, text, ha="center", va="bottom", fontsize=9)
            ax.set_ylim(0, 1.25 * top)
            plain(ax, title)
            ax.set_xlabel("Correlation", color=MUTED)
        axes[0].set_ylabel("Simulated records", color=MUTED)
        finish(figure, path,
               f"Blue: {len(values)} simulations of the winters 1982–2026, six climate models. "
               "Warming removed with a curve from climate models.")  # fmt: skip
