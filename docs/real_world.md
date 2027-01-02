# Experiment 5: which claims survive in the real world?

2 January 2027. Run with `teleconn verdicts`. The choices are fixed in section 3.12 of the
[research plan](research_plan.md) and were committed (`ca4f881`) before any observed link was
computed.

Main record: the 45 winters 1982–2026, satellite sea ice. Every method is calibrated on unrelated
pairs of simulations of the same winters, so that it gives 5% false alarms.

## Verdicts

| Claim | Verdict, 1982–2026 | With 1952–2026 |
|---|---|---|
| Control: El Niño deepens the Aleutian Low | **Holds,** in 6 of 7 methods | Holds, in 6 of 7 |
| A. Barents–Kara ice drives the NAO | **Holds** with its own method and three others. **Not evidence of cause,** see below | Cross mapping only |
| B. El Niño drives winter ice | **Holds for the whole Arctic, one winter later.** Not found in any single region | Same, and in the Bering Sea |
| C. The Atlantic drives winter ice | Not found in any region | Hudson Bay only, where the two ice datasets disagree |
| D. Winter ice leads the NAO by one year | Not found | Not found |
| E. Ice drives the indices more than the reverse (our manuscript) | **Not supported** | Not supported |

"Not found" is weak evidence for B and C, as explained below.

![Calibrated p-values](real_verdicts.png)

**Common practice finds far more.** With global temperature controlled and no calibration, the seven
methods that use time order report 22 of the 98 possible links of claims B and C. After calibration
and correction for many tests, one is left. In the manuscript's transfer entropy setup, Atlantic → ice
has p = 0.005, the lowest value the test can give, in five of seven regions. Unrelated simulations do
as well in 34–71% of cases.

## A. Barents–Kara ice and the NAO: a real association, an unproven cause

Less ice in autumn goes with a lower NAO in winter: r = 0.44 (0.17 to 0.65).

![Observed links against the simulations](real_strength.png)

**It is not a product of chance alone, warming or slow variability.**

- None of 163 simulations of the same winters is as strong.
- It appears in both ice datasets, in both halves of the period, and after leaving out any one winter
  (r at least 0.38).

**But it is not good evidence that the ice is the cause.**

- **It is much stronger than the experiments allow.** The observations imply 19 hPa per million km²
  (7 to 29). The ice-removal experiments give −1.7 ± 2.9 (IPSL), −1.3 ± 2.8 (CanESM5) and
  +3.6 ± 3.7 (CNRM-CM6-1).
- **It was absent before.** In 1952–1981, r = −0.14 (−0.48 to 0.23), although ice data are poor then.
- **Part of it is shared with the weather.** Controlling for autumn pressure over the Urals lowers it to
  0.34, and for all six candidates to 0.33 (p = 0.04).
- Ranks give a weaker link than values do (Spearman 0.29, p = 0.05), so strong winters matter.

Three explanations remain: the real effect is several times larger than in the models, something else
drives both, or this is a rare coincidence in a link that was published because it was strong.
Calibration cannot separate them. This agrees with [Siew et al. (2021)](https://doi.org/10.1126/sciadv.abg4893),
who found that simulations rarely show such winters, and that the ice does not drive them when they do.

## B. El Niño and Arctic ice one winter later

After an El Niño winter, the whole Arctic has less ice in the next winter, given this winter's ice:
r = −0.54 (−0.72 to −0.29).

- **The experiments agree on the sign:** −0.06 (−0.14 to 0.02) in CESM2 and −0.07 (−0.13 to −0.02) in
  IPSL. Simulations also show it on average (−0.20), but only 2 of 163 are as strong as observed.
- It is present in both datasets and weaker, but of the same sign, in 1952–1981 (−0.30, p = 0.12).
- **Controlling for global temperature hides it** (information flow, p = 0.22), because that removes
  part of El Niño.
- We did not predict this particular link. It was found by one method out of seven, and it is the one
  result here that deserves a follow-up.

## C and B by region: absence of evidence

With 45 winters, calibrated methods find a real link rarely, if it is as strong as in the models:

| Method | El Niño → ice | Atlantic → ice | El Niño → pressure |
|---|---|---|---|
| Lagged regression | 16% | 16% | 97% |
| Cross mapping | 7% | 16% | 53% |
| Information flow | 6% | 6% | 9% |
| PCMCI+ | 0% | 15% | 37% |

Starting from even odds that an Atlantic → ice link exists, not finding it with regression lowers the
belief to 47%. Finding it would raise it to 76%. For El Niño → pressure, the same numbers are 3% and 95%.
**So 45 winters can test the strong link, and can hardly test the weak ones.**

## E. Our earlier claim

The manuscript's own transfer entropy setup favours "ice leads" in 58% of unrelated pairs, where nothing
drives anything. In the observations the difference has the **opposite** sign (−0.019), and 72% of unrelated
pairs lean more towards the ice. This is our simplified version, with three indices, regions instead of grid cells,
and the next winter instead of the next year.

## Is the calibration fair?

After removing warming, the observed Atlantic and Barents–Kara ice vary less slowly than in most
models over these 45 winters (year-to-year correlation −0.04 against 0.15–0.38, and 0.33 against
0.46–0.70). Slow variability is what causes false alarms, so the calibration is probably too strict
rather than too lenient.

## Limits

- **Calibration removes chance and slow variability, not common causes.** Claim A shows the difference.
- These are our versions of the claims, not replications: different regions, seasons and periods.
- CNRM-CM6-1 and IPSL have few extended simulations (6 and 11), so their error rates are rough.
- HadISST is partly reconstructed before 1979.
- PCMCI+ with 45 winters often drops El Niño links, as Experiment 3 showed.

## Checks of the observed series

El Niño matches NOAA's index (r = 1.00), the NAO and North Pacific pressure match the NCEP reanalysis
(0.99), and whole-Arctic ice area matches NSIDC's index (0.98–0.99, with the hole at the pole added).

## What was done after seeing results

| Addition | Why |
|---|---|
| Strength, periods, single winters and common causes for A | It was found against the experiments' advice |
| One-winter effect of El Niño in the imposed-Pacific runs | To test the other unexpected link |

The definition of "holds", the methods and the calibration were not changed. Tables:
`outputs/real_*.csv`. The observed series are in `data/observations.csv`.
