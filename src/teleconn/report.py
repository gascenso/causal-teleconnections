"""Tables and figures written to outputs/."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from teleconn import truth
from teleconn.regions import NAMES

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
