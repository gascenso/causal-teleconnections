# Can causal methods detect Arctic teleconnections in a short record?

Research plan, January 2027. Numbers marked **(pilot)** are preliminary and come mostly from one climate model, CESM2. Results and limits: [pilot.md](pilot.md).

## The idea in one page

Many papers, including our earlier transfer entropy manuscript, apply a causal method to about 45 years of data and report that "A drives B". Nobody can check whether the method was right, because we cannot rerun the real climate with El Niño switched off.

In a climate model we can. Modelling centres have already run experiments where they remove Arctic sea ice, or force the tropical Pacific to follow a chosen path, and record what changes. Those runs tell us what causes what **in that model**.

So we treat each causal method like a diagnostic test that needs validating before use:

1. **False alarms.** Give the method cases where no causal link can exist. How often does it report one?
2. **Sensitivity.** Give it cases where the experiments show a link exists. How often does it find it, with the right direction and sign, from 45 years of data?
3. **Diagnosis.** Only then apply it to the real observations, knowing how much a positive result is worth.

The paper is therefore about **how far the methods can be trusted for Arctic teleconnections**, and about which published links survive once that is known. It is not another list of links. Transfer entropy becomes one of the methods being tested.

---

## Part 1. Introduction (paper-style)

### Why the question matters

Arctic sea ice and the large-scale climate modes appear to influence each other. El Niño and Atlantic variability have been linked to regional sea ice. In the other direction, sea-ice loss has been proposed as a driver of the North Atlantic Oscillation (NAO), of cold winters in the mid-latitudes, and even of El Niño itself ([Deng and Dai, 2024](https://doi.org/10.1126/sciadv.adk3990); [Liu et al., 2022](https://doi.org/10.1038/s41467-022-32705-2)). These links matter for seasonal forecasting and for knowing what further ice loss will do outside the Arctic.

### The problem: direction is hard to establish

Most evidence comes from correlation and regression on the satellite record, which started in late 1978. Three features of the system make this risky:

- **Two-way coupling.** Winds move and melt ice, and ice may alter winds. A correlation does not say which came first.
- **Shared warming.** Two series that both respond to greenhouse gases correlate even if they never interact.
- **Persistence.** Sea ice and ocean temperatures change slowly, so there are far fewer independent samples than data points.

The ice-to-atmosphere debate shows the consequences. Observations suggested a strong winter response to ice loss. [Blackport and Screen (2021)](https://doi.org/10.1175/JCLI-D-20-0293.1) found that the links seen in observations and coupled models are absent or much weaker when only the sea ice is prescribed. They concluded that the statistics are inflated by the atmosphere acting on the ice. Sixteen models agree that ice loss weakens the mid-latitude westerlies, but only slightly ([Smith et al., 2022](https://doi.org/10.1038/s41467-022-28283-y)).

### The proposed solution: causal methods

The field has responded by adopting methods designed to go beyond correlation:

| Study | Method | Finding |
|---|---|---|
| [Kretschmer et al. (2016)](https://doi.org/10.1175/JCLI-D-15-0654.1) | Causal networks | Barents–Kara ice drives the winter circulation |
| [Siew et al. (2020)](https://doi.org/10.5194/wcd-1-261-2020) | Causal networks | The ice–NAO pathway is detectable, but appears in only 16% of resampled records |
| [Siew et al. (2021)](https://doi.org/10.1126/sciadv.abg4893) | Regression, resampled model runs | Winters that look like an ice–NAO link are not driven by the ice |
| [Docquier et al. (2022)](https://doi.org/10.1029/2021GL095892), [Dörr et al. (2024)](https://doi.org/10.1029/2024GL108195) | Information flow | Ranking of the drivers of Arctic and Barents–Kara ice |
| [Galytska et al. (2023)](https://doi.org/10.1029/2022JD037978) | Causal networks | Climate models do not robustly reproduce the observed networks |
| [Vaideanu et al. (2026)](https://doi.org/10.1038/s41612-026-01438-0) | Cross mapping and information flow | Warming, Atlantic variability and ENSO drive winter ice |
| Our earlier manuscript | Transfer entropy | Ice drives the indices more than the reverse |

### What is missing: nobody has checked these methods on this problem

These methods can disagree on the same data. [Docquier et al. (2024)](https://doi.org/10.5194/npg-31-115-2024) applied two of them to the same climate indices: one named the Arctic Oscillation as the main driver, the other ENSO. With no known answer, there is no way to say which was right.

**Testing causal methods is not new.** Many studies do it, but on artificial systems whose links are written into the equations:

| Field | Study | Test system |
|---|---|---|
| Climate | [McGraw and Barnes (2018)](https://doi.org/10.1175/JCLI-D-17-0334.1) | Simple random series |
| Climate | [Tibau et al. (2022)](https://doi.org/10.1017/eds.2022.11) | Simplified stochastic climate model |
| Climate | [Docquier et al. (2024)](https://doi.org/10.5194/npg-31-115-2024), [Lohmann et al. (2026)](https://doi.org/10.5194/npg-33-313-2026) | Small sets of equations |
| Hydrology | [Ombadi et al. (2020)](https://doi.org/10.1029/2020WR027251), [Liang et al. (2025)](https://doi.org/10.1007/s00477-025-02977-3) | Conceptual hydrological models |
| Epidemiology | [Krämer et al. (2026)](https://doi.org/10.1371/journal.pcbi.1013859) | Two-virus transmission model |

The last is the closest in spirit. With shared seasonal forcing, Granger causality, transfer entropy and cross mapping reported links in about two thirds of the cases where none existed.

**Using experiments as the answer key is not new either, but it comes from other fields.** In economics, [LaLonde (1986)](https://econpapers.repec.org/RePEc:aea:aecrev:v:76:y:1986:i:4:p:604-20) compared statistical estimates of a job-training programme with a randomised trial and found that many failed. In biology, [CausalBench (2025)](https://doi.org/10.1038/s42003-025-07764-y) scores methods against gene-perturbation experiments. It was built because results on synthetic data do not carry over to real systems.

**In climate science the pieces exist separately:**

- **Experiments without causal methods.** Blackport and Screen compared statistics with prescribed-ice runs, but tested only regression, and only for ice affecting the atmosphere.
- **Causal methods without using the experiments as truth.** [Karmouche et al. (2024)](https://doi.org/10.5194/esd-15-689-2024) applied a causal network to runs with a controlled Pacific. They used the control as an assumption to orient some links, not to score the method.
- **Many simulated histories without experiments.** [Di Capua et al. (2023)](https://doi.org/10.5194/wcd-4-701-2023) drew 24-year samples from 600 simulated years to see how causal estimates vary, and compared them with reanalysis.
- **The same testing idea for a different question.** ForceSMIP ([Wills et al., 2026](https://staff.cgd.ucar.edu/cdeser/docs/submitted.wills.forcemip.oct25.pdf), *Journal of Climate*) uses large ensembles to score methods that separate warming from natural variability.

**The gap.** I found no study, for the Arctic or for climate teleconnections in general, that scores causal methods against climate-model intervention experiments. I searched the web and OpenAlex full text, and followed citations of 15 key papers. I also searched the full text of the closest candidates for any use of the experiments. Siew et al. (2020) and [Kaufman et al. (2024)](https://doi.org/10.1088/2752-5295/ad1f40), flagged earlier, mention the ice-removal experiments but do not test their method against them. Scopus and Web of Science still need checking.

### Why filling the gap is worth a paper

Without knowing the error rates, a reported causal link cannot be interpreted. The pilot suggests the problem is serious:

- **Real links are usually missed.** A genuine ENSO effect on ice is detected in 16% of 45-year records. It takes about 600 years to reach 76% **(pilot)**.
- **Some detections carry almost no information.** In an approximate copy of Vaideanu's Atlantic setup, cross mapping reports a link in 4.2% of cases when one is possible and 3.5% when it is impossible **(pilot)**.
- **Standard precautions can backfire.** Lohmann et al. call including a confounder such as global temperature crucial, and our manuscript did so too. But El Niño itself warms the globe. Controlling for global temperature flipped the sign of the ENSO–ice link in 65% of robust cells when all variables came from the same season. With a lagged design there were no flips, but the average link doubled **(pilot)**.

---

## Part 2. Research questions and contributions

| | Question | What the paper contributes |
|---|---|---|
| **Q1** | How often do causal methods report a link that cannot exist? | False-alarm rates under realistic warming and persistence, where earlier tests used synthetic data |
| **Q2** | When a link does exist, do they recover its presence, direction and sign? | **Main novelty:** causal methods scored against climate-model intervention experiments |
| **Q3** | How many years of data are needed? | Detection curves by link strength and record length |
| **Q4** | Why do the methods fail when they do? | Separate tests of persistence, warming control and too many variables |
| **Q5** | Which published Arctic links survive? | A re-assessment of the real record with calibrated thresholds |

**What we must not claim:** the first test of causal methods, the first use of interventions as truth, or a new algorithm. The claim is that climate science already owns the experiments needed to validate these methods, and has not used them for that.

---

## Part 3. Experimental plan

### 3.1 Why the current data are not enough

The earlier manuscript used PIOMAS sea ice, ten indices and GISTEMP, for 1978–2020. That is one history of about 41 usable winters, which creates three problems:

1. **Error rates cannot be measured from one record.** That needs many records of the same length.
2. **There is no known answer** to score against.
3. **PIOMAS is partly a model product and stops in 2020.** Reviewer 2 asked for purely observed ice.

From that work we keep the transfer entropy estimator, rewritten and checked against the original. The indices and GISTEMP will be downloaded again, up to the present.

### 3.2 The three kinds of data

**A. Free-running simulations: many alternative histories.** A modelling centre runs the same model 20–70 times. The equations are identical, and so are the greenhouse gases, volcanoes and solar input. Only the starting state differs. In CESM2 each run starts in 1850, either from a different year of a long earlier run or from the same ocean with a tiny temperature change.

Because weather is chaotic, small differences grow until the sequences of events have nothing in common. The result is the **same climate but a different history**: the same average temperature, warming, and kind of El Niños, but in different years.

![Two CESM2 simulations](two_simulations.png)

How similar are two simulations? Average correlation over all 1,225 pairs of CESM2 runs, 74 winters **(pilot)**:

| Variable | Correlation between simulations | Why |
|---|---|---|
| NAO | 0.01 | Almost pure chance |
| El Niño | 0.03 | Almost pure chance |
| Barents–Kara ice | 0.30 | Partly warming |
| North Atlantic temperature | 0.79 | Mostly warming |
| Global temperature | 0.87 | Mostly warming |

Once the shared warming is removed, the correlations scatter about as widely as chance predicts. Runs started from the same ocean state are no more alike than the others.

Each 45-year stretch of each run plays the role of "the observations", except that we have hundreds.

**B. Intervention experiments: the known answers.** Three sets, each answering one question:

| Experiment | What was changed | Question answered |
|---|---|---|
| Imposed Pacific (known as "pacemaker" runs) | Tropical Pacific temperatures follow observations; everything else evolves freely | What does ENSO do to the ice? |
| Imposed Atlantic (DCPP) | North Atlantic held in a warm or a cold state for ten years | What does Atlantic variability do to the ice? |
| Ice removal (PAMIP) | The same year repeated many times with present-day or reduced Arctic ice | What does the ice do to the atmosphere? |

**C. Observations: the real patient.** Used only in the last experiment.

An experiment must be compared with free-running simulations **of the same model**. That decides which models are useful:

| Model | Free-running members | ENSO→ice | Atlantic→ice | Ice→atmosphere |
|---|---|---|---|---|
| CESM2 | 50 | yes (10 runs) | – | yes (200) |
| IPSL-CM6A-LR | 32 | yes (10 runs) | yes (50 warm, 50 cold) | yes (200) |
| EC-Earth3 | 22 | – | yes (32, 32) | yes (74) |
| CanESM5 | 40 | – | – | yes (300) |
| MIROC6 | 50 | – | – | yes (100) |
| CNRM-CM6-1 | 21 | – | – | yes (449) |

The warming signal in the imposed-Pacific runs is removed with the average of the free-running members.

The last column gives the smaller of the reduced-ice and present-day run counts in the ESGF catalogue. Section 3.10 lists all of them. MIROC6's reduced-ice runs sit on one Japanese server that was down in January 2027, so this model is missing for now.

EC-Earth3 has 50 more members, but they start in 1970 and are too short for our records. CanESM5 has 25 more in a second variant with a slightly different climate; we use the variant of its ice-removal runs.

### 3.3 What we download, and from where

All of it is public. Large ensembles are streamed and reduced on the fly, so little is stored.

| Data | Source | Size | Status |
|---|---|---|---|
| Imposed Pacific, CESM2, 1930–2014 | [NCAR GDEX d651068](https://gdex.ucar.edu/datasets/d651068/) | 2.8 GB | In this repository |
| Imposed Pacific, IPSL, 1920–2014 | ESGF (the CMIP6 archive) | 1.8 GB | In this repository |
| Imposed Atlantic, IPSL and EC-Earth3 | ESGF | 6.0 GB | In this repository |
| Six free-running ensembles | Amazon and Google clouds | About 2 GB kept | In this repository |
| Ice-removal experiments, 5 models | ESGF | 5.1 GB | In this repository |
| Satellite sea ice, 1978–2026 | [NOAA/NSIDC Climate Data Record V6](https://noaadata.apps.nsidc.org/NOAA/G02202_V6/) | 0.1 GB | In this repository |
| Sea ice from 1950 | [HadISST](https://www.metoffice.gov.uk/hadobs/hadisst/) | Small | In this repository |
| Observed ocean temperature, pressure and global temperature | NOAA ERSST v5, JRA-3Q, GISTEMP v4 | 0.3 GB | In this repository |
| The free-running ensembles, 2015–2026 | Same clouds, scenario runs | 0.3 GB kept | In this repository |

"In this repository" means fetched by its commands, not stored in Git.

Ice data before satellites are partly reconstructed. For observations, the satellite period is therefore the main analysis and 1950–present a sensitivity check.

### 3.4 Which links we test

A short list, fixed in advance, so that we are not fishing:

| | Link | Source of truth |
|---|---|---|
| L0 | **Positive control:** ENSO → winter pressure over the North Pacific | Imposed Pacific, 2 models |
| L1 | ENSO (Niño3.4) → regional ice | Imposed Pacific, 2 models |
| L2 | Atlantic variability (AMV) → regional ice | Imposed Atlantic, 2 models |
| L3 | Pan-Arctic ice → NAO | Ice removal, 5 models (6 with MIROC6) |
| L4 | Barents–Kara ice → NAO | Regional ice removal: IPSL, CanESM5, CNRM (and MIROC6) |
| L5 | NAO → regional ice | No experiment exists. Large-sample estimate only, labelled as such |
| L6 | Ice → ENSO | Exploratory: long coupled ice-removal runs, 3 of our models |

**Why a positive control.** El Niño deepening the Aleutian Low is one of the best-established teleconnections. If a method misses even that, its failures on weak Arctic links mean little. It also gives us a strong link to set beside the weak ones, and widens the paper beyond the Arctic. It needs no new experiments, only the pressure files from runs we already use.

- **Seasons.** Predictor in October–December and target in January–March, always controlling for the target's own October–December value. A second set targets September ice, as in the manuscript.
- **Regions.** Barents–Kara, Greenland–Nordic, Baffin–Labrador, Hudson Bay, Bering, Okhotsk, Chukchi–Beaufort and Laptev–East Siberian, plus the whole Arctic. Regions with almost no variability in a season are excluded by a fixed rule.

### 3.5 Which methods, and why these

| Method | What it asks | Why it is included |
|---|---|---|
| Same-season correlation | Do they vary together? | The field's default, so the baseline |
| Lagged regression | Does X now go with Y later? | The usual first step towards direction |
| Granger causality (linear) | Does X improve a forecast of Y beyond Y's own past? | The simplest method that handles persistence |
| Transfer entropy | The same, allowing nonlinear links | Our method. Run as in the manuscript and in a version with fewer variables |
| Information flow (Liang–Kleeman) | How much does X contribute to the evolution of Y? | Used by Docquier, Dörr and Vaideanu |
| Convergent cross mapping | Can X be reconstructed from Y's history? | Used by Vaideanu |
| PCMCI+ | Which links remain after controlling for the other variables? | Standard causal-network method, from the same family as Kretschmer, Siew and Galytska |

This covers what the Arctic literature actually uses. Adding newer algorithms would test methods on which no Arctic claim depends. The exact setup of each method is fixed in section 3.9.

**Only some methods give a sign.** Transfer entropy and cross mapping return a strength, not "more" or "less" ice. They are scored on presence and direction only. The sign of an information flow means "more or less predictable", not "more or less ice", so it is not scored either.

**Handling warming.** Each method is run with five treatments: nothing, linear trend removed, global temperature controlled for, the same after taking El Niño out of it, and the ensemble average removed. The last is the ideal case, because averaging all members isolates the warming signal. It is impossible in the real world, so it shows the best any method could do. A further option, one of the better single-record methods from ForceSMIP, can be added if the simple ones perform badly.

### 3.6 The five experiments

**Experiment 1: false alarms (Q1).** Take an index from simulation 12 and the sea ice from simulation 31. They are separate computer runs, so nothing in one can affect the other. **No causal link can exist, but a predictive one can**, because both respond to the same greenhouse gases and volcanoes.

That is the point of the test. If a method reports a link here, it may be a correct statement about prediction, but it is wrong as a statement about cause. Pilot result for Granger causality and Barents–Kara ice:

| Index | Link reported, different simulations, nothing done about warming | Same, warming removed |
|---|---|---|
| El Niño | 4% | 4% |
| North Atlantic temperature | 13% | 7% |
| Global temperature | 15% | 7% |

A trustworthy combination of method and warming treatment should report about 5%.

Why not just shuffle the years? That would destroy the warming and the persistence, which are what cause false alarms. Swapping between replicates is an established statistical idea ([Yuan and Shou, 2023](https://doi.org/10.1101/2023.03.13.531689)). Large ensembles provide the replicates.

- *Configuration:* 6 models × 2 record lengths (45 and 75 years) × 5 warming treatments × 8 method setups × about 44 index–target–direction combinations × 500 random pairs. About 10 million tests. Longer records are added with fewer pairs.
- *Output:* false-alarm rate for each method and treatment.

**Experiment 2: establish the truth (Q2).** For each link and model, compute the effect from the intervention runs with a 95% interval:

- *ENSO→ice:* average the imposed-Pacific runs, subtract the warming signal, and regress ice on the imposed Pacific temperature.
- *Atlantic→ice:* warm minus cold runs, per degree of Atlantic change.
- *Ice→NAO:* reduced-ice minus present-day runs, per million km² of ice removed.

Each link is then labelled **present** (interval excludes zero), **negligible** (interval lies within a small band fixed in advance) or **undetermined**. Undetermined links are not used for scoring, so a noisy experiment cannot count for or against a method.

**Experiment 3: recovery (Q2 and Q3).** Draw records of each length from the free-running simulations and apply every method.

- *Record lengths:* 45, 75, 150, 300, 600 and 1,500 years.
- *Direction test:* in the imposed-Pacific runs nothing can drive the Pacific, so any "ice → El Niño" or "pressure → El Niño" link is wrong by construction.
- *Output:* how often the link is found, how often direction and sign are right, and the years needed to find it 80% of the time.
- *Key distinction:* if a method is right with thousands of years but fails with 45, the data are the problem. If it is wrong even with thousands, the method is.

Results are also plotted against link strength. If real links are stronger than modelled ones, as some argue, readers can read off the matching curve.

**Experiment 4: why methods fail (Q4).** Five controlled tests, three already piloted. The exact setup is in section 3.11:

| Test | Setup | Pilot result |
|---|---|---|
| Persistence | Two unrelated series, one slow and one fast | False slow→fast signal one month ahead, none at 12 months |
| Too many variables | Replace GISTEMP with random noise | Noise alone reproduces 72% of the drop our manuscript credits to climate change |
| Controlling for global temperature | With and without it, against the known answer | Distorts the ENSO–ice link, as described in Part 1 |
| Time averaging | Monthly against seasonal data | Not piloted |
| Missing common causes | Regression with unlimited data against the experiments, adding causes one at a time | Suggested by the ice → NAO result |

**Experiment 5: back to the real world (Q5).** Re-test published claims on observed data, using thresholds from Experiment 1 that give a true 5% false-alarm rate. Candidates:

- Barents–Kara ice → winter NAO (Kretschmer, Siew)
- Atlantic variability and Niño3 → winter ice (Vaideanu)
- A winter ice pattern over the Labrador and Barents seas → the NAO one year later ([Caian et al., 2018](https://doi.org/10.1007/s00382-017-3618-9)). An earlier version of this plan had the direction wrong
- Our own claim that ice drives the indices more than the reverse

Each gets a detection result and a measure of **how much that result should change our mind**: the chance of detecting a real link divided by the chance of a false alarm. A ratio near 1 means a detection is uninformative. In the pilot it is about 1.2 for Atlantic→ice with cross mapping, and about 3 for ENSO→ice with Granger over 45 years.

### 3.7 Safeguards

- **Develop on one model, test on the others.** All choices are tuned on CESM2, then frozen before the other five models are analysed.
- **Multiple testing.** False-discovery correction within each family of links.
- **Spread between models is reported,** not averaged away.

### 3.8 Computing

It should run on your laptop. At pilot speeds, Experiment 1 takes minutes for most methods and several hours for transfer entropy, whose significance tests need 200 repeats each. The other experiments are smaller, apart from downloads.

### 3.9 Choices fixed before Experiments 1 and 3

> **Results:** see [experiments_1_3.md](experiments_1_3.md).

Written before any of these tests was run. The commit history shows the order.

**Records.** A record holds *n* winters, named after their January. Each has an autumn (October–December) and a winter (January–March).

| Record | Winters | Built from |
|---|---|---|
| 45 | 1970–2014 | One simulation. The warming of the satellite era |
| 45 early | 1925–1969 | One simulation. Little warming, for contrast |
| 75 | 1940–2014 | One simulation |
| 150, 300, 600, 1,500 | 1940–2014 | 2, 4, 8 or 20 different simulations joined. No test uses pairs of years across a join |

**Pairings.** *Cross* (Experiment 1): indices from one simulation, ice and North Pacific pressure from another. *Same* (Experiment 3): all from one simulation. *Imposed* (direction test): the imposed-Pacific runs.

**Number of draws.** Cross: 500 random pairs for 45, 45 early and 75. Same: every simulation once for those three. Longer records: 100 draws each, and 40 for 1,500 years, where even the largest ensemble holds fewer than three separate records. Imposed: all 10 runs.

**Warming treatments**, applied to each series and season separately:

1. *None.*
2. *Trend:* linear trend removed, for each simulation in the record.
3. *Global temperature:* regression on the same season's global temperature removed. In cross pairs it comes from the simulation that supplies the indices.
4. *Global temperature without El Niño:* as 3, after removing El Niño's own imprint from the global temperature by regression.
5. *Ideal:* average of all free-running simulations removed. Impossible with real data.

**Methods.** X is the supposed driver, Y the supposed target.

| Name | Setup | A link is reported when |
|---|---|---|
| Same-season correlation | Winter X with winter Y | t-test, p < 0.05 |
| Lagged regression | Autumn X with winter Y | t-test, p < 0.05 |
| Granger | Autumn X with winter Y, given autumn Y | t-test, p < 0.05 |
| Transfer entropy, compact | As Granger, allowing nonlinear links | Above 95% of records with shuffled X years |
| Transfer entropy, manuscript | X in each of the five months August–December; Y in December as its past. Global temperature, when used, enters as five more monthly variables | Same |
| Information flow | Yearly October–March means, as in Vaideanu et al. | Liang's (2014) error formula, p < 0.05 |
| Cross mapping | Yearly October–March means, five-year history of Y, as in Vaideanu et al. | Above 95% of records with phase-randomised X |
| PCMCI+ | Summer, autumn and winter values of El Niño, the Atlantic index, the NAO and Y together (no NAO when Y is North Pacific pressure); linear test, threshold 0.05 | An arrow X → Y, from autumn or within winter |

- Transfer entropy uses 8 neighbours, as in the manuscript, and 200 shuffles (100 for records of 300 years or more). Each variable is standardised.
- The manuscript's own lead time, one year later, is not used: the experiments tell us the effect on the next winter.
- **With our seasonal setup, information flow gives the same test as Granger.** Liang's measure is the Granger coefficient times a factor, and its error is that coefficient's error times the same factor, which cancels in the test. So only the yearly setup adds anything.

**Scoring.**

- *False-alarm rate:* share of cross records with a reported link. Acceptable if at most 7.5%, the usual liberal criterion ([Bradley, 1978](https://doi.org/10.1111/j.2044-8317.1978.tb00581.x)).
- *Hit rate:* share of same-simulation records where a link labelled *present* in Experiment 2 is reported, with the right sign if the method gives one. The wrong-sign rate is given separately.
- *Links labelled negligible* are reported separately. *Undetermined* links are not scored.
- *Informativeness:* hit rate divided by the false-alarm rate of the same link, record and treatment.
- *Years needed:* record length at which the hit rate reaches 80%, interpolated on a logarithmic axis.
- *Intervals:* simulations are resampled, not draws, because draws share simulations. For joined records, which overlap heavily, the interval assumes only as many independent records as there are disjoint ones.

**Added while developing on CESM2,** after seeing its 45-year results:

- *Treatment 4.* Treatment 3 produced many false "El Niño → ice" links, because El Niño is part of the global temperature. The complete CESM2 results showed that treatment 4 is only a partial remedy: global temperature still contains the previous winter's El Niño and the NAO. It is kept unchanged.
- *PCMCI+ with direction ignored,* as an extra row. It separates links that were missed from links that were found but not oriented.

**Order.** Run on CESM2, fix any errors, and commit. After that commit nothing in this section changes, and the other five models are analysed. That commit is titled "Freeze the setup of Experiments 1 and 3".

**Not covered yet.** September ice is left for a later sensitivity check.

### 3.10 Choices fixed before the ice → NAO analysis

> **Results:** see [ice_to_nao.md](ice_to_nao.md).

Written before any effect was computed from the full set of runs. Two things were already known:

- The pilot had looked at 100 reduced-ice and 100 present-day runs of CESM2 and of CanESM5. Both intervals included zero.
- [Smith et al. (2022)](https://doi.org/10.1038/s41467-022-28283-y) analysed 16 models. With the same NAO definition they report a December–February response of −0.4 to −1.2 hPa to the reduced ice, and estimate that yearly ice changes explain less than 10% of the NAO's yearly variation. So the size of the effect is not our finding. **What is new is scoring the methods against it.**

**Runs.** Each covers one year with today's ocean temperatures and an imposed ice cover.

| Model | Today's ice | Less ice | More ice (pre-industrial) | Less ice, Barents–Kara only |
|---|---|---|---|---|
| CESM2 | 200 | 200 | 200 | – |
| IPSL-CM6A-LR | 200 | 200 | 200 | 200 |
| EC-Earth3 | 74 | 172 | – | – |
| CanESM5 | 300 | 300 | 100 | 100 |
| CNRM-CM6-1 | 500 | 449 | 100 | 100 |

**Ice imposed.** From the official fields given to every model, as ice area in the regions of section 3.4:

| | Autumn (October–December) | Winter (January–March) |
|---|---|---|
| Whole Arctic, today | 9.2 million km² | 13.0 |
| Less ice | −3.5 | −1.6 |
| More ice | +1.6 | +1.5 |
| Barents–Kara, less ice | −0.6 | −0.4 |

**Effect.** Regression of the January–March NAO on the imposed ice area over all runs of a model: three ice levels for the whole Arctic (two in EC-Earth3), two for Barents–Kara. CNRM has two batches with different starting years, so each batch gets its own average.

**Scale.** The effect is multiplied by the yearly standard deviation of the ice and divided by that of the NAO, both from the free-running simulations, 1940–2014, with their average removed. This is done twice, with the autumn and with the winter ice, because the experiment changes both and the methods see only one. Autumn is the main result, since most methods use autumn ice.

**Labels.** As in Experiment 2. *Present*: p < 0.05 after false-discovery correction over the drivers of one model. *Negligible*: the 95% interval lies within ±0.1 on **both** scales. *Undetermined*: anything else. The same rule is applied to the precision-weighted average of the models, which describes these models only.

**Control.** With less ice, the Arctic must warm: land north of 60°N for the whole-Arctic runs, and the Barents–Kara box for the regional runs, in January–March, from 50 runs per experiment. If it does not in every model, the calculation is wrong.

**Checks, reported whatever they show.** December–February instead of January–March, to compare with Smith et al.; less ice and more ice separately; and whether those two agree.

**Scoring the methods.** No method is run again. The records of Experiments 1 and 3 already contain "whole Arctic → NAO" and "Barents–Kara → NAO".

- For each method: how often the link is reported in records from one simulation, next to the same share for unrelated pairs.
- A small effect can be detected honestly in a long record. The **justified rate** is the power of a t-test for the end of the interval furthest from zero, on either scale. A method *over-reports* if its rate, with its whole 95% interval, lies above both 7.5% and the justified rate.
- The regression of winter NAO on autumn ice over all free-running winters, with and without the autumn NAO as a control, is compared with the experiment. If they disagree, more data will not fix the method. The same-season regression is shown beside them.

### 3.11 Choices fixed before Experiment 4

> **Results:** see [why_methods_fail.md](why_methods_fail.md).

Written before any of these tests was run. The problems themselves were already visible in Experiments 1 to 3; these tests ask what causes them. Each takes the earlier records and **changes one thing only**. If that thing is the cause, the error rate should return to normal, meaning at most 7.5% false alarms. All methods, thresholds and random pairs are those of section 3.9 unless stated.

**Test 1. Slow variability.**

- *Change:* the winters of the indices are put in random order, with all months of a winter kept together. Every value stays the same. Only the slow rise and fall is lost.
- *Records:* unrelated pairs, 45 and 75 winters, with the trend removed and with warming removed perfectly.
- *Reading:* with perfect removal, a fall to normal blames slow natural variability. With the trend removed, it blames that or warming that is not a straight line.
- *Prediction from theory:* if both series carry over from one year to the next with correlations a and b, chance correlations have (1 + ab) / (1 − ab) times the usual variance. The false-alarm rate this implies for lagged regression is compared with the observed one, link by link.

**Test 2. Too many variables.**

- *Manuscript setup:* transfer entropy on untreated data with no control, with global temperature, and with global temperature whose years are in random order, so that it contains no information. Same-simulation records of 45 winters. *Result:* the share of the drop in transfer entropy that the scrambled control reproduces.
- *Real link:* El Niño → North Pacific pressure in CESM2 and IPSL, trend removed, with 0, 1, 2, 5 or 10 columns of random noise as extra controls, five times each. Compact transfer entropy and Granger, 45 to 300 years. *Result:* the share of records in which the link is still found.

**Test 3. Global temperature.** The warming control is replaced, in records of 45 and 75 winters, unrelated and same-simulation:

| Control | Contains the warming | Contains this simulation's El Niño |
|---|---|---|
| Its own global temperature (as in treatment 3) | Yes | Yes |
| Global temperature of a third simulation | Yes | No |
| Average of the model's simulations | Yes, exactly | No |
| Average of the **other five models** | Yes, roughly | No |

*Reading:* if false El Niño → ice links disappear with the last three, El Niño's share of global temperature is the cause. The last one could be used with real data, so it is also a candidate remedy. It is judged on false alarms and on hits.

**Test 4. Time averaging.** Monthly instead of seasonal data, for 45 winters, with the trend removed and with perfect removal. Each calendar month is treated separately. The driver is taken one month before the target and the target's own previous month is the control.

- *Winter months:* targets January to March, three rows per winter.
- *All months:* twelve rows per year.
- Lagged regression and Granger for both. Compact transfer entropy for the winter months only, because of its cost.
- *Result:* false alarms (unrelated pairs), known links found (same simulation) and wrong directions (pressure → El Niño in the imposed-Pacific runs), next to the seasonal results. PCMCI+ on monthly data is not tested.

**Test 5. Missing common causes.**

- *Is regression right with unlimited data?* For every link with an experiment, the regression over all free-running winters (1940–2014, average of the simulations removed) is compared with the experiment: lagged regression, Granger, and Granger with the other two of El Niño, the Atlantic and the NAO added. Both are expressed per degree of the driver, or per area of ice, and then scaled by the yearly variation of the free-running simulations.
- *What explains the excess for ice → NAO?* Autumn candidates are added to Granger one at a time and then all together: El Niño, the Atlantic, North Pacific pressure, pressure over the Urals (45–70°N, 40–85°E, as in Siew et al., 2021), ice of the same region in the previous summer and, for Barents–Kara, ice in the rest of the Arctic. The list is fixed here. Urals pressure is the one new series and is streamed from the same archives.
- *Caution:* a candidate could also be a step between ice and NAO, and controlling for a step hides a real effect. The experiments already include every step, so they remain the reference.

### 3.12 Choices fixed before Experiment 5

> **Results:** see [real_world.md](real_world.md).

Written before any link was computed from observations. The published claims are known, and so is our earlier manuscript, which used 1978–2020 data.

**Observations.** The same indices and regions as in the models, recomputed from gridded data:

| Series | Source |
|---|---|
| Sea ice, main analysis | NOAA/NSIDC satellite record, version 6. Three missing months (July 1984, December 1987, January 1988) are filled from the neighbouring months' anomalies |
| Sea ice, longer check | HadISST, partly reconstructed before 1979 |
| El Niño and Atlantic indices | NOAA ERSST v5 |
| NAO, North Pacific pressure | JRA-3Q reanalysis |
| Global temperature | GISTEMP v4 |

- *Main record:* the 45 winters 1982–2026, each with the autumn before it.
- *Check:* the 75 winters 1952–2026, with HadISST ice.

**Calibration on the same winters.** The error rates so far come from model winters up to 2014. Ice loss sped up later, so the models are extended to 2026 with scenario runs (SSP2-4.5; SSP3-7.0 for CESM2). Simulations available: CESM2 50, MIROC6 50, CanESM5 25, EC-Earth3 21, IPSL 11, CNRM-CM6-1 6.

- *Unrelated pairs:* as in Experiment 1, same winters as the observations. All pairs of different simulations, at most 500 per model.
- *Same simulation:* every simulation once. Those without an extension use the winters ending in 2014.

**Warming** is removed in three ways: a warming curve averaged over climate models (main, following Experiment 4), a linear trend, and global temperature (the common practice). For observations the curve is the average of the six models. For a model it is the average of the other five.

**Calibrated p-value.** The share of unrelated pairs with a p-value at least as small as the observed one, averaged over the models with equal weight. A method that raises too many false alarms is thereby held to a stricter standard, link by link. The lowest and highest value over the models are also given.

**The claims.** Each is tested with the method closest to the one its authors used. The other methods are shown beside it.

| Claim | Links | Its own method |
|---|---|---|
| A. Barents–Kara ice drives the NAO (Kretschmer et al., 2016) | Barents–Kara → NAO | PCMCI+ |
| B. El Niño drives winter ice (Vaideanu et al., 2026) | El Niño → each region | Cross mapping, information flow |
| C. The Atlantic drives winter ice (Vaideanu et al., 2026) | Atlantic → each region | Cross mapping, information flow |
| D. Winter ice leads the NAO by one year (Caian et al., 2018) | Winter ice of Baffin–Labrador, Barents–Kara and Okhotsk → next winter's NAO | Lagged regression, and Granger |
| E. Ice drives the indices more than the reverse (our manuscript) | All index–ice links | Transfer entropy, manuscript setup |
| Control: El Niño deepens the Aleutian Low | El Niño → North Pacific pressure | Lagged regression, Granger |

These are our versions of the claims, with our regions and seasons, not exact replications.

**A link counts as found** if its calibrated p-value is below 0.05 after false-discovery correction over the regions of its claim, with the warming curve removed. The verdict is:

- *Holds:* found with the claim's own method.
- *Found otherwise:* only with other methods.
- *Not found:* with none.

For claim E the measure is the average transfer entropy from ice to index minus that from index to ice. It is compared with the same measure in unrelated pairs, where nothing drives anything, and within single simulations.

**How much should a result change our mind?** For links that the experiments show to exist in a model, the hit rate at the calibrated threshold is computed in that model. Starting from even odds, a detection raises the belief in a link to hit rate / (hit rate + false-alarm rate). A missed detection lowers it to the corresponding value. This assumes that real links are as strong as in the models. For ice → NAO the experiments show almost no effect, so no such number exists. Instead, the share of reports within single simulations is given.

**Also reported:** the size of each observed link compared with the same link in the simulations, and how slowly the observed series vary compared with the models, because that decides which model's error rates are the most relevant.

---

## Part 4. What could happen

### Every clear outcome is a paper

| Outcome | Message |
|---|---|
| Methods work with long records but not with 45 years | The tools are sound, the record is too short. Here is how long you need |
| Methods fail even with thousands of years | Causal claims from these methods need experimental support |
| One method is clearly better | A recommendation, plus a re-assessment of published links |

The only outcome that kills the paper is **experiments too noisy to say what the truth is**, so we test that first.

### Step 1 is a go/no-go test

> **Result: GO.** See [go_no_go.md](go_no_go.md).

Run Experiment 2 only.

- **Go** if the ENSO→ice effect is clear in at least one region in both available models, **and** the Atlantic→ice effect is clear in at least two of three.
- **No-go** otherwise. We stop, having spent little.

The positive control (L0) must also come out clearly. If it does not, the pipeline is wrong, not the climate.

**Choices fixed before the analysis was run** (the commit history shows the order):

- **Seasons.** The driver is the October–December mean. The decision uses ice in the following January–March. Ice in the following September is reported but does not count.
- **Regions.** The eight regions of section 3.4 and the whole Arctic, as latitude–longitude boxes in `regions.py`. A region is skipped if its year-to-year standard deviation is below 1% of its ocean area. The whole Arctic is always kept. (Added after seeing the ice areas but before computing any effect: its box includes much ice-free ocean, so the 1% rule would have dropped it by mistake.)
- **ENSO effect.** For each imposed-Pacific run, subtract the free-running average from the ice and regress the rest on the imposed Niño3.4. The effect is the mean slope over the runs. Its interval uses the spread between runs, widened for the error in the free-running average.
- **Atlantic effect.** Each warm run has a cold twin that starts from the same state, and every pair starts from a different one. The effect is the mean warm-minus-cold difference over the pairs, leaving out the first year. The imposed states are one standard deviation above and below normal, so half the difference is the effect of one standard deviation.
- **Labels.** *Present*: p < 0.05 after false-discovery correction over the regions of one model and season. *Negligible*: the 95% interval lies within ±0.1 standard deviations of ice per standard deviation of the driver, which is 1% of the variance. *Undetermined*: anything else.
- **Placebo.** The same calculation is repeated on runs where the effect is zero by construction: free-running simulations treated as imposed-Pacific runs, and cold Atlantic runs paired with each other. A link should be reported in about 5% of these repeats.

The ENSO part looks promising. Ten imposed-Pacific runs should resolve every grid cell where the true correlation exceeds 0.1, judging from CESM2's own variability **(pilot)**. Ice→NAO is the weak point: the interval includes zero in all four models checked so far, with 100 runs each **(pilot)**. [Peings et al. (2021)](https://doi.org/10.1175/JCLI-D-20-0613.1) also found 100 runs too few. Four of our six models have at least 200, which helps. It is therefore not part of the go/no-go rule.

### Known weaknesses

- **A model is not the real world.** We claim something about methods, not about the Arctic. A method that fails in six realistic simulated climates has not earned trust in ours. The reverse is weaker: success in models does not guarantee success in reality.
- **ENSO→ice has truth in only two models.** Public data offer no more that I could find.
- **Ice-removal experiments are not like-for-like.** They impose large, lasting losses, while the methods see year-to-year changes. We compare sign and rough size only.

### How this answers Reviewer 1

| Objection | Where it is answered |
|---|---|
| Direction may be an artefact of persistence | Experiments 3 and 4 test it directly |
| Controlling for global temperature is a problem for ENSO | Experiment 4 measures the damage |
| Statistical causality is not physical causality | Experiment 2 supplies the physical answer, and we score against it |

### Where to send it

The closest relatives point to these journals:

| Journal | Why it fits |
|---|---|
| *Earth System Dynamics* (first choice) | Published Karmouche et al.; referee reports and replies are public |
| *Journal of Climate* | Published McGraw and Barnes, Blackport and Screen, and ForceSMIP. Also where the Arctic reviewers are |
| *Nonlinear Processes in Geophysics* | Published Docquier et al. and Lohmann et al.; the most methodological, and a safe fallback |
