# Pilot results

Exploratory results from January 2027 that motivated the [research plan](research_plan.md). They
come mainly from 50 CESM2 simulations, winters 1951–2024. They are not publication-ready.

## The earlier manuscript

An earlier study used transfer entropy on PIOMAS sea ice and ten climate indices (1978–2020, 41
winters). Its main conclusions did not hold:

- None of its 40 comparisons survived false-discovery correction.
- Conditioning on random noise reproduced 72% of the drop it attributed to climate change, and
  97% in the ice→index direction. With 41 samples, the estimator shrinks whenever five
  conditioning variables are added.

## How similar are two simulations?

![Two CESM2 simulations](two_simulations.png)

| Variable | Average correlation between simulations |
|---|---|
| NAO | 0.01 |
| El Niño | 0.03 |
| Barents–Kara ice | 0.30 |
| North Atlantic temperature | 0.79 |
| Global temperature | 0.87 |

With the shared warming removed, correlations scatter about as widely as chance predicts.

## False alarms

Share of cases where Granger causality reports "index → Barents–Kara ice". A cross pair takes the
index and the ice from different simulations, so no causal link can exist. Chance is 5%.

| Index | Cross pairs, warming left in | Cross pairs, warming removed | Same simulation, warming removed |
|---|---|---|---|
| El Niño | 4% | 4% | 4% |
| North Atlantic temperature | 13% | 7% | 28% |
| Global temperature | 15% | 7% | 2% |

The last column rests on 50 simulations only.

Persistence alone also matters. For two unrelated series of 60 values, the textbook Granger test
gives 6% false alarms at moderate persistence and 10% when both have lag-1 correlation 0.9.

## Detecting real links

ENSO → ice, at grid cells where 3,700 simulated winters show a robust link (median partial
correlation 0.10):

| Record length (years) | 45 | 74 | 150 | 300 | 600 |
|---|---|---|---|---|---|
| Detected | 16% | 25% | 40% | 58% | 76% |

## Ice and the NAO

| Direction | Partial correlation, all simulations | Detected in 45 years | Wrong sign |
|---|---|---|---|
| NAO → ice | 0.29 | 45% | 3% |
| Ice → NAO | 0.03 | 6% | 34% |

Response of the NAO to losing 1 million km² of ice, in hPa:

- Same-season regression: +5.4 (4.5 to 6.3), the wrong sign if the experiment below is right.
- Lagged Granger: −0.6 (−1.2 to −0.05).
- Ice-removal experiment, CESM2: −1.5 ± 2.0 for the whole imposed loss, not yet scaled per km².
  The interval includes zero, as it does in the three other models checked.

## Controlling for global temperature

El Niño warms the globe, so global temperature is not a neutral control. Adding it flipped the
sign of the ENSO–ice link in 65% of robust cells when all variables came from the same season.
With a lagged design there were no flips, but the average link doubled.

## Limits

- One climate model for almost everything.
- The cross-mapping and information-flow tests only approximate the setup of Vaideanu et al.
  (2026): they omit its 8-EOF filter and fix the embedding dimension at 4.
- The pilot's Atlantic index had no land mask. The index in this repository does.
