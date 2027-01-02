# Experiments 1 and 3: false alarms and recovery

2 January 2027. Every method, on records of 45 to 1,500 years from six climate models, run with
`teleconn trials` and `teleconn scores`. The setup is fixed in section 3.9 of the
[research plan](research_plan.md). It was developed on CESM2 and frozen (commit `48a4ef7`) before
the other five models were analysed.

## In short

1. **The El Niño–ice links are too weak for the record.** With 45 years and the
   trend removed, no method finds a real one in more than 20% of records. Even with warming removed
   perfectly, the best method for each link needs 160 to 740 years.
2. **Atlantic–ice links fail differently: the tests themselves are not valid.** They report links
   between unrelated series too often. With a linear trend removed, longer records make this worse.
3. **Controlling for global temperature creates false links** instead of removing them.
4. **No causal method is clearly better than simple regression.** For El Niño links none finds more.
   For Atlantic links PCMCI+ gives fewer false alarms, but rarely settles the direction.

## False alarms

Indices come from one simulation and ice from another, so every reported link is false. A sound
test reports about 5%.

![False alarms with 45 years of data](false_alarms.png)

**NAO and ice: no problem.** About 5% for almost every method, in every model. El Niño and ice are
also fine with 45 years once a linear trend is removed. The methods and our code work when their
assumptions hold.

**Atlantic and ice: two separate causes.**

| Lagged regression, Atlantic → ice | 45 years | 75 years |
|---|---|---|
| Nothing done about warming | 62% (53–95) | 69% (54–96) |
| Linear trend removed | 15% (11–32) | 42% (29–87) |
| Warming removed perfectly | 15% (9–32) | 19% (10–53) |
| Trend removed, test corrected for persistence | 9% (6–19) | 26% (16–75) |
| Removed perfectly, corrected for persistence | 7% (5–16) | 10% (5–29) |

Median over six models, with the range in brackets.

- *Warming that is not a straight line.* From 1940 to 2014, removing a linear trend leaves a shared
  signal behind. Ideal removal needs many simulations, so it is impossible with observations.
- *Slow natural variability.* Two unrelated series that both change slowly often look related, and
  the usual test counts every winter as independent. About half of these false links are positive
  and their average is zero, so the simulations are not sharing a signal. The problem is largest
  where the Atlantic is slowest: EC-Earth3, then CNRM-CM6-1.

**More data makes it worse.** A leftover shared signal becomes significant once the record is long
enough.

![False alarms by record length](false_alarms_by_length.png)

## Controlling for global temperature

El Niño is part of the global temperature (r = 0.71 in CESM2). Removing global temperature from the
ice therefore puts El Niño into the ice.

- False El Niño → ice links rise from 3% to 30% with lagged regression and from 4% to 20% with
  Granger.
- **It can reverse a real link.** In IPSL, El Niño slightly reduces Arctic ice. After this
  treatment, lagged regression reports an increase in half of the records and never the decrease.
- The earlier manuscript conditioned transfer entropy on global temperature. That setup reports false
  links in 66% of Atlantic → ice pairs, 37% of ice → Atlantic and 27% of ice → El Niño.
- Taking El Niño out of global temperature first helps only partly. Last winter's El Niño and the
  NAO are still in it, and create other false links.

## Recovering real links

Each cell gives the share of records in which a link known to exist is found, next to the false
alarms for that same link. The first number means something only if it is much larger than the second.

![Links found and years needed](recovery.png)

- **El Niño → North Pacific pressure,** the strong link, is found every time by correlation,
  regression and Granger. Transfer entropy finds it in 56–94% of records, cross mapping in 31–60%,
  PCMCI+ in 28–54%, and yearly information flow in 3–10%.
- **Atlantic → ice** is found often, but so are links that do not exist. In EC-Earth3, lagged
  regression finds the link with Greenland–Nordic ice in 45% of records and a false one in 38%.
- **PCMCI+ has the fewest false alarms but misses most arrows.** El Niño changes so little
  from autumn to winter that it often drops both seasons as duplicates.
- **For Atlantic links PCMCI+ has the best balance, if its arrows are ignored.** With 45 years and
  the trend removed it reports 46% of the five real links, against 7% false alarms. But it rarely
  settles the direction: Atlantic → ice in 15% of records, ice → Atlantic in 13%. The experiments
  prove the first and do not test the second.

## Direction

In the imposed-Pacific runs nothing can influence El Niño, so "pressure → El Niño" is always wrong.
With 45 years and the trend removed, out of 10 runs for each model:

| Method | CESM2 | IPSL |
|---|---|---|
| Same-season correlation (has no direction) | 8 | 9 |
| Lagged regression | 0 | 5 |
| Cross mapping | 4 | 4 |
| Granger, both transfer entropies, information flow, PCMCI+ | 0 or 1 | 0 or 1 |

This is indicative only: the ten runs of a model share one Pacific history.

## What limits these results

- **True effects are known in three models only,** and El Niño → ice in two. The hit rates for 45
  years rest on 50 (CESM2), 32 (IPSL) and 22 (EC-Earth3) simulations, so they are uncertain by up to
  about 20 points.
- **Long records overlap.** Even the largest ensemble holds fewer than three separate 1,500-year
  records. Read those as rough values.
- **CESM2's El Niño is about 45% too strong,** so its El Niño links look easier to find than they are.
- **EC-Earth3's global temperature is damped over winter land.** The files give a surface temperature
  of −18 °C for eastern Siberia in January, against −34 °C for the air above it (one simulation). This
  touches only the two treatments that use global temperature, in this model. Found later, not corrected.
- **PCMCI+ looks for direct links, the experiments give total effects.** In long records it sometimes
  reports the opposite sign for this reason, in up to 100% of cases for one link.
- **"Warming removed perfectly" is not always the best case.** Removing a trend also removes some
  slow natural variability, which lowers Atlantic false alarms in some models, and hits with them.

## What was decided after seeing results

| Change | When |
|---|---|
| Fifth warming treatment; PCMCI+ with direction ignored | After CESM2, before the other models |
| Correction for persistence (`teleconn persistence`, [Bretherton et al., 1999](https://doi.org/10.1175/1520-0442(1999)012<1990:TENOSD>2.0.CO;2)) | After all six models |
| Showing hits next to false alarms in one figure | After all six models |

Full tables are in `outputs/`: `rates.csv`, `recovery.csv`, `years.csv` and `persistence.csv`.
