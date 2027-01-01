# Go/no-go result: GO

1 January 2027. Experiment 2 of the [research plan](research_plan.md), run with `teleconn truth`.
The choices were committed before any effect was computed.

| Condition | Result |
|---|---|
| El Niño clearly changes North Pacific pressure in both models (positive control) | Yes |
| El Niño clearly changes winter ice in at least one region in both models | Yes |
| The Atlantic clearly changes winter ice in at least two models | Yes |

![Effects on winter ice](go_no_go.png)

## Links established, winter

Effects are in standard deviations of the target per standard deviation of the driver.

| Driver | Model | Target | Effect | 95% interval | Ice area |
|---|---|---|---|---|---|
| El Niño | CESM2 | North Pacific pressure | −0.40 | −0.46 to −0.34 | |
| El Niño | IPSL | North Pacific pressure | −0.42 | −0.48 to −0.36 | |
| El Niño | CESM2 | Okhotsk | +0.18 | +0.09 to +0.27 | +19,000 km² per °C |
| El Niño | CESM2 | Bering | −0.10 | −0.15 to −0.05 | −12,000 km² per °C |
| El Niño | IPSL | Whole Arctic | −0.09 | −0.14 to −0.04 | −61,000 km² per °C |
| El Niño | IPSL | Baffin–Labrador | −0.08 | −0.13 to −0.03 | −20,000 km² per °C |
| Warm Atlantic | IPSL | Baffin–Labrador | −0.32 | −0.40 to −0.24 | −53,000 km² |
| Warm Atlantic | EC-Earth3 | Baffin–Labrador | −0.23 | −0.34 to −0.12 | −17,000 km² |
| Warm Atlantic | EC-Earth3 | Greenland–Nordic | −0.20 | −0.31 to −0.09 | −32,000 km² |
| Warm Atlantic | IPSL | Whole Arctic | −0.22 | −0.33 to −0.12 | −85,000 km² |
| Warm Atlantic | EC-Earth3 | Whole Arctic | −0.32 | −0.47 to −0.16 | −94,000 km² |

Atlantic ice areas are for one standard deviation of Atlantic variability. All regions, and
September, are in `outputs/truth.csv`.

**Placebo.** Where no effect exists, the calculation reports a link in 4.9% to 5.5% of repeats.

## What it means for the next experiments

- **The answers are clear but the El Niño effects on ice are weak,** about 1% to 3% of the
  year-to-year variance. Forty-five years of data should miss most of them.
- **The two models disagree on where El Niño acts.** Methods must be scored within each model.
- **The Atlantic effect is stronger and more consistent,** but Atlantic variability is slow, so
  one record holds few independent examples of it.

## Checks made afterwards

These are exploratory, from a one-off script. Experiment 3 will repeat them properly.

- At least 9 of 10 imposed-Pacific runs agree on the sign of every El Niño link above, and leaving out
  any single run changes little.
- Lagged regression over all free-running winters (4,200 in CESM2, 3,008 in IPSL) falls inside
  the experiment's interval for every El Niño link above.
- One mismatch among the links not established: for the Bering Sea in IPSL, regression gives
  −0.14 and the experiment −0.07 (−0.14 to 0.00).
- CESM2's own El Niño is about 45% stronger than the observed one (1.5 against 1.0 °C), so its
  free-running simulations will make El Niño links look easier to detect than they are.
