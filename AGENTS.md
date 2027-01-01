# Working on this repository

Read `docs/research_plan.md` first. It defines the questions, experiments and go/no-go rule.

## Design

- Keep the code lean: one package, one command line, small functions, explicit arguments.
  Add an abstraction only when two real uses need it.
- Use the existing dependencies. Justify any new one.
- No notebooks with results, copies of files or dated variants. Git keeps the history.
- Put generated results and figures in `outputs/`, which is not tracked.

## Scientific rules

- Choices are tuned on CESM2 and frozen before the other models are analysed.
- Links, regions and thresholds are fixed in advance in the plan. Change the plan first.
- An intervention run is only compared with free-running simulations of the same model.
- Report undetermined results as undetermined.

## Before finishing a change

Run `ruff check .`, `ruff format .` and `pytest`. Test numerical code against a known answer.
