# Experiment 4: why the methods fail

2 January 2027. Run with `teleconn why`. Each test repeats earlier records and changes one thing
only. The choices are fixed in section 3.11 of the [research plan](research_plan.md) and were
committed (`0e2f4f0`) before any test was run.

## In short

| Suspected cause | Verdict | Evidence |
|---|---|---|
| Slow variability | **Confirmed.** It causes the false Atlantic–ice links that remain once warming is removed | Shuffling the years brings every method back to about 5% |
| El Niño inside global temperature | **Confirmed.** It causes the false El Niño → ice links | 30% false alarms with global temperature, 3% with a measure of warming that has no El Niño in it |
| Too many variables | **Partly.** It weakens transfer entropy, but does not explain every drop | Ten columns of noise cut real links found from 95% to 69% (CESM2) and 68% to 48% (IPSL) |
| Monthly data | **Harmful for most methods,** helpful for Granger | False El Niño → ice links rise from 3% to 38% with lagged regression, and stay near 5% with Granger |
| Missing common causes | **Confirmed for the whole Arctic → NAO.** Mostly unexplained for Barents–Kara → NAO | Five common causes remove the whole excess in the first case; the best one removes about 30% in the second |

![What happens when one thing is changed](why.png)

## 1. Slow variability

The Atlantic and the ice both drift slowly, so two unrelated series often drift together. When the
years of the indices are shuffled, every value stays the same and only the drift is lost. False
alarms then return to 1–7% for every method, link type and record length (average over the models).

- **The standard correction assumes too short a memory.** It expects each year to remember only the
  year before. That predicts well which links are worst (r = 0.95 between predicted and observed
  false alarms) but not how bad they get: for Atlantic → ice it predicts 13% at both 45 and 75 years,
  against 15% and 19% observed. In CNRM-CM6-1 and EC-Earth3 it predicts 21% and 26% at 75 years,
  against 48% and 53%. Their Atlantic varies over decades.
- With only a trend removed, warming that is not a straight line adds to this. At 75 years,
  Atlantic → ice false alarms reach 87% in CanESM5.

## 2. Global temperature

Lagged regression, median over six models. False alarms come from unrelated pairs. "Found" is the
share of real links found with the right sign.

| Warming removed with | False El Niño → ice, 45 / 75 years | False Atlantic → ice, 45 / 75 | Atlantic → ice found, 45 / 75 |
|---|---|---|---|
| Linear trend | 3% / 3% | 15% / 42% | 38% / 64% |
| Global temperature | **30% / 36%** | 18% / 28% | 30% / 55% |
| Global temperature of another simulation | 3% / 4% | 25% / 37% | 50% / 78% |
| Warming curve of **other models** | **3% / 2%** | **11% / 24%** | 35% / 74% |
| Warming curve of the same model | 3% / 3% | 10% / 18% | 38% / 70% |
| Removed perfectly | 2% / 2% | 15% / 19% | 55% / 84% |

- **The cause is El Niño's share of global temperature.** Any measure of warming without this
  simulation's El Niño removes the false links.
- **The reversed link is repaired too.** In IPSL, global temperature turned the true decrease of
  Arctic ice during El Niño into an increase in 50% of 45-year records. With the other controls this
  never happens.
- **A warming curve from other climate models is a usable remedy.** It can be applied to real
  observations, and does as well as or better than a linear trend on false alarms. It does not cure
  slow variability. The idea is not new: [Steinman et al. (2015)](https://doi.org/10.1126/science.1257856)
  used model averages in a similar way.
- **It must be removed before the analysis.** In the manuscript's setup, warming enters transfer
  entropy as extra variables instead. False Atlantic → ice links then rise from 40% with no control
  at all to 66% with global temperature, and are still 62% with the model's exact warming curve.
  A likely reason is the shuffling test, which also breaks the tie between the driver and the warming.

## 3. Too many variables

**A real link.** El Niño → North Pacific pressure, 45 years, with columns of pure noise as controls:

| Noise columns | 0 | 1 | 2 | 5 | 10 |
|---|---|---|---|---|---|
| Transfer entropy, CESM2 | 95% | 92% | 92% | 84% | 69% |
| Transfer entropy, IPSL | 68% | 65% | 59% | 61% | 48% |
| Granger, CESM2 | 100% | 100% | 100% | 99% | 97% |
| Granger, IPSL | 100% | 98% | 99% | 95% | 86% |

From 150 years the loss disappears.

**The manuscript's argument.** It read the drop in transfer entropy after adding global temperature as
the contribution of climate change. Here the years of global temperature were scrambled, so that it
contains no information:

| Links | Without control | Global temperature | Scrambled | Share of the drop reproduced |
|---|---|---|---|---|
| El Niño → pressure | 0.098 | 0.066 | 0.066 | 100% |
| Ice → index | 0.136 | 0.115 | 0.122 | 67% |
| Index → ice | 0.060 | 0.028 | 0.060 | 0% |

So **a drop proves nothing by itself:** it can be entirely an artefact. But it is not always one. The
pilot's figure of 72%, from the observed record, does not hold as a general rule.

## 4. Monthly data

45 winters, trend removed, one month ahead. Median false alarms over six models, and mean share of
real links found:

| | Seasonal | Monthly, winter | Monthly, all year |
|---|---|---|---|
| **False El Niño → ice** | | | |
| Lagged regression | 3% | 17% | 38% |
| Granger | 4% | 6% | 4% |
| Transfer entropy, compact | 5% | 22% | – |
| **False Atlantic → ice** | | | |
| Lagged regression | 15% | 35% | 56% |
| Granger | 10% | 11% | 12% |
| Transfer entropy, compact | 7% | 19% | – |
| **Real El Niño → ice found** | | | |
| Granger | 9% | 20% | 20% |

- Neighbouring months repeat each other, so 540 months are far from 540 independent cases.
- **Granger is largely protected** because it controls for the target's own previous month. It then
  finds twice as many real El Niño → ice links, though still only one in five.
- Transfer entropy uses the same control but is not protected, because its shuffling test treats
  months as independent.
- **Direction gets worse.** In the imposed-Pacific runs, where nothing can affect El Niño, lagged
  regression reports "pressure → El Niño" in 19 of 20 runs with all months, against 5 of 20 with
  seasonal data. Granger goes from 1 to 4.

## 5. Missing common causes

![Regression against the experiments](why_regression.png)

With all simulated winters (75 from each of 21 to 50 simulations per model), how does regression
compare with the experiments?

- **El Niño → ice and pressure: it is right.** None of the 15 links differs significantly. Its
  problem in practice is only the short record.
- **Ice → NAO: it is too strong** in 4 of 8 cases.
- **Atlantic → ice: no verdict.** Five of 12 links differ, mostly because EC-Earth3's regression is
  stronger. But the experiments last only ten years, the ice response is still growing at their end
  in IPSL, and EC-Earth3's own slow swings are almost four times larger than the imposed one. The
  two may not measure the same thing.

**What explains the excess for ice → NAO?** Share of the gap between Granger and the experiments that
remains after adding each autumn cause (average over the models):

| Added cause | Whole Arctic | Barents–Kara |
|---|---|---|
| None | 100% | 100% |
| El Niño | 63% | 97% |
| Atlantic | 74% | 94% |
| North Pacific pressure | 95% | 97% |
| Urals pressure | 56% | 71% |
| Rest of the Arctic ice | – | 101% |
| Ice last summer | 177% | 216% |
| All together | **None left** (p = 0.19) | 130% (p = 0.002) |

- **Whole Arctic:** El Niño, the Atlantic and Urals pressure each explain part of it.
- **Barents–Kara:** Urals pressure, proposed by Siew et al. (2021), is the only candidate that helps
  noticeably, and most of the gap remains.
- **A clue:** controlling for last summer's ice doubles the gap. So the link comes from ice changes
  that form *during* autumn, not from those already there. This points to autumn weather acting on
  both, but does not prove it.

## Practical advice that follows

1. Remove warming first, with a curve from climate models. Do not use observed global temperature
   when El Niño is involved.
2. Distrust a link between two slowly varying series, even after the standard correction.
3. With about 45 years, keep the number of variables small, and do not read a drop after adding one as
   evidence.
4. With monthly data, always control for the target's own past.
5. If the expected effect is small, a common cause is a more likely explanation than the effect.

## Limits

- Monthly PCMCI+ was not tested.
- "Warming curve of other models" was tested among models. The real world may differ from the models
  more than they differ from each other.
- A candidate cause could also be a step between ice and NAO. The experiments include every step, so
  the comparison with them still holds.
- The ice-removal experiments keep ocean temperatures fixed. Part of the remaining Barents–Kara gap
  may come from that (see [ice_to_nao.md](ice_to_nao.md)).

## What was changed after seeing results

| Change | Why |
|---|---|
| Transfer entropy is no longer scored on its sign | A mistake in my first version: it has no sign. False alarms were not affected |
| The drop in transfer entropy is summarised as in the manuscript: negative values as zero, 99th percentile | The plain average has no meaning, because most values are negative |
| No verdict on Atlantic → ice in section 5 | Found when checking why the two models differ |

Full tables are in `outputs/why_*.csv`.
