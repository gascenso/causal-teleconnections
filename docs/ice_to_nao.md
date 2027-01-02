# Does sea ice affect the winter NAO, and which methods get it right?

2 January 2027. Experiment 2 for sea ice, run with `teleconn ice`. The choices are fixed in section
3.10 of the [research plan](research_plan.md) and were committed (`e2f4d18`) before any effect was
computed.

## In short

1. **The ice barely affects the NAO from year to year.** In the experiments, a typical yearly swing
   in autumn ice moves the winter NAO by 0.01 of its own yearly swing (95% interval 0.002 to 0.020),
   or about 0.1 hPa. Showing that in a real record would take more than 20,000 years.
2. **With 45 years, methods that use time order mostly stay silent,** which is right. Same-season
   correlation and cross mapping report the link too often in some models.
3. **With thousands of years, regression and Granger find an effect five times too large** for the
   whole Arctic. More data would not correct them.
4. **For the whole Arctic, El Niño and the Atlantic explain about 60% of that excess.** For
   Barents–Kara ice they explain almost none of it.

![Experiments against regression](ice_to_nao.png)

## The true effect

| Driver | Model | Effect | 95% interval | Label |
|---|---|---|---|---|
| Whole Arctic | CESM2 | +0.01 | −0.01 to +0.02 | Negligible |
| | IPSL-CM6A-LR | +0.02 | −0.00 to +0.04 | Negligible |
| | EC-Earth3 | +0.03 | −0.05 to +0.12 | Undetermined |
| | CanESM5 | +0.01 | −0.00 to +0.03 | Negligible |
| | CNRM-CM6-1 | +0.00 | −0.01 to +0.02 | Negligible |
| | **Average** | **+0.011** | **+0.002 to +0.020** | Present, but tiny |
| Barents–Kara | IPSL-CM6A-LR | −0.05 | −0.13 to +0.03 | Undetermined |
| | CanESM5 | −0.04 | −0.14 to +0.05 | Undetermined |
| | CNRM-CM6-1 | +0.09 | −0.00 to +0.19 | Undetermined |
| | **Average** | **−0.01** | **−0.06 to +0.05** | Negligible |

Standard deviations of the January–March NAO per standard deviation of autumn ice. Positive means
that less ice lowers the NAO. The averages describe these models only. For Barents–Kara ice the
models may disagree (p = 0.06).

**The calculation passes its checks.**

- With less ice the Arctic warms in every model (0.6 to 1.1 °C over land), and with more ice it cools.
- The December–February NAO falls by 0.6 to 1.2 hPa when the full 3.5 million km² of autumn ice is
  removed. [Smith et al. (2022)](https://doi.org/10.1038/s41467-022-28283-y) report 0.4 to 1.2 hPa
  from 16 models, so **this result confirms theirs and is not new**.
- Less ice and more ice give slopes that agree within their errors in all four models that have both.
- CanESM5 and CNRM-CM6-1 publish the ice they used. The loss matches the official fields within about
  10% (one run per experiment, one-off script).

## What the methods say with 45 years

Share of records in which "ice → NAO" is reported, with the trend removed (median over the models),
next to the share for unrelated pairs. The last column counts the models in which the method
over-reports by the rule in the plan.

| Method | Whole Arctic | Unrelated | Over-reports | Barents–Kara | Unrelated | Over-reports |
|---|---|---|---|---|---|---|
| Same-season correlation | 20% | 4% | 3 of 5 | 20% | 5% | 0 of 3 |
| Lagged regression | 8% | 4% | 0 | 10% | 6% | 0 |
| Granger | 6% | 4% | 0 | 10% | 6% | 0 |
| Transfer entropy, compact | 9% | 5% | 0 | 8% | 5% | 0 |
| Transfer entropy, manuscript | 5% | 5% | 0 | 5% | 4% | 0 |
| Information flow | 9% | 7% | 0 | 9% | 5% | 0 |
| Cross mapping | 12% | 7% | 2 of 5 | 22% | 5% | 0 |
| PCMCI+ | 0% | 1% | 0 | 6% | 2% | 0 |
| PCMCI+, direction ignored | 6% | 3% | 0 | 42% | 5% | 3 of 3 |

- Same-season correlation and PCMCI+ without its arrows cannot tell direction. They are probably
  seeing the NAO acting on the ice. In the same season, more Barents–Kara ice goes with a **lower**
  NAO in all five models (−0.12 to −0.21), which the experiments do not show.
- The Barents–Kara experiments are less precise, so the rule is lenient there: a rate of up to 19–24%,
  depending on the model, could be justified.

## What regression says with all the data

Average over the models, 75 winters from each of 21 to 50 simulations per model, with warming removed
perfectly.

| Estimate | Whole Arctic | Barents–Kara |
|---|---|---|
| **Experiments** | **+0.011** (0.002 to 0.020) | **−0.01** (−0.06 to +0.05) |
| Lagged regression | +0.062 (0.042 to 0.082) | +0.071 (0.047 to 0.096) |
| Granger | +0.058 (0.038 to 0.077) | +0.088 (0.063 to 0.113) |
| The same, controlling for El Niño and the Atlantic | +0.029 (0.008 to 0.051) | +0.082 (0.055 to 0.108) |

- All differences from the experiments are significant (p < 0.01, or p < 0.04 if the experiments are
  scaled by winter ice) except the last one for the whole Arctic (p = 0.13). In CNRM-CM6-1 that one
  remains (p = 0.003).
- **What is left for Barents–Kara is unexplained.** Another common driver is possible:
  [Siew et al. (2021)](https://doi.org/10.1126/sciadv.abg4893) point to pressure over the Urals. So is
  a real difference between natural and imposed ice changes (see the limits). Tested since: Urals
  pressure explains about 30% ([why_methods_fail.md](why_methods_fail.md)).

## What this means for the paper

- **Whole Arctic:** the effect is far below what 45 winters can show, so a reported link says almost
  nothing.
- **Barents–Kara,** the subject of most published claims, is less settled. The average is close to
  zero, but CNRM-CM6-1 allows a modest effect. Even there, 45 winters would show it at most a quarter
  of the time.
- El Niño → ice showed methods limited by **too little data**. Ice → NAO shows a second failure that
  more data **does not cure**: causes that were left out.
- Our earlier manuscript claimed that ice drives the indices more than the reverse. For the NAO,
  these experiments give no support to a meaningful effect of the ice.

## Limits

- **The experiments are not like-for-like.** They impose a large, lasting loss with a fixed pattern
  and fixed ocean temperatures. Natural swings are smaller, differ in pattern and come with ocean
  changes. Part of the gap between regression and experiments may come from this.
- **We assume the effect grows in proportion to the ice.** The comparison of less and more ice
  supports this, but not tightly.
- **Models may underestimate the real response.** Smith et al. put the key feedback 1.2 to 3 times
  too weak. Three times the upper limit would still be only 0.06.
- **MIROC6 is missing.** Its reduced-ice runs exist only on a Japanese server that did not answer on
  2 January 2027.
- **EC-Earth3 is imprecise:** 74 runs with today's ice, and ice that varies twice as much as elsewhere.

## What was decided after seeing results

| Change | Why |
|---|---|
| Regression controlling for El Niño and the Atlantic | To see where the excess comes from |
| Averages of the regressions over models, and p-values of their difference from the experiments | The plan said "compared" without naming a test |

The labelling code was also corrected once after the first run to follow the rule in the plan. It
changed one label: the average for the whole Arctic on the winter scale, from undetermined to negligible.

Full tables are in `outputs/`: `ice_effects.csv`, `ice_checks.csv`, `ice_regression.csv` and
`ice_reported.csv`.
