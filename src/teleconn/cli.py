"""Command line: fetch the data, reduce them to series and run the analyses."""

import argparse
from pathlib import Path

from teleconn.download import download, is_complete, read_manifest
from teleconn.ensembles import MODELS, save_ensemble
from teleconn.failures import failures_report
from teleconn.ice_removal import ice_report
from teleconn.observations import save_observations
from teleconn.persistence import persistence_report
from teleconn.records import RECORDS
from teleconn.report import trials_report, truth_report
from teleconn.series import EXPERIMENTS, save_series
from teleconn.trials import run_trials
from teleconn.verdicts import verdicts_report


def status(data: Path) -> None:
    for group, files in read_manifest(data).groupby("group"):
        done = [is_complete(data, row) for row in files.itertuples()]
        print(f"{group:20s} {sum(done):5d}/{len(done)} files, {files.bytes.sum() / 1e9:.1f} GB")
    for model in ("CESM2", *MODELS):
        count = len(list((data / "ensembles" / model).glob("*.nc")))
        print(f"{model:20s} {count:5d} free-running simulations")


def main() -> None:
    parser = argparse.ArgumentParser(prog="teleconn", description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"), help="data folder")
    commands = parser.add_subparsers(dest="command", required=True)
    get = commands.add_parser("download", help="download the intervention experiments")
    get.add_argument("groups", nargs="*", help="groups in data/manifest.csv (default: all)")
    ensemble = commands.add_parser("ensemble", help="stream a free-running ensemble")
    ensemble.add_argument("models", nargs="*", help=f"any of CESM2, {', '.join(MODELS)}")
    ensemble.add_argument("--recent", action="store_true", help="2015-2026, from scenario runs")
    commands.add_parser("status", help="show which data are present")
    reduce = commands.add_parser("series", help="reduce simulations to monthly regional series")
    reduce.add_argument("experiments", nargs="*", help=f"any of {', '.join(EXPERIMENTS)}")
    commands.add_parser("truth", help="Experiment 2: effects in the intervention experiments")
    trials = commands.add_parser("trials", help="Experiments 1 and 3: run every method on records")
    trials.add_argument("models", nargs="+", choices=("CESM2", *MODELS))
    trials.add_argument("--records", nargs="+", default=list(RECORDS), choices=RECORDS)
    trials.add_argument("--workers", type=int, default=12, help="parallel processes")
    commands.add_parser("scores", help="Experiments 1 and 3: error rates and figures")
    commands.add_parser("persistence", help="check of the false alarms caused by slow variability")
    commands.add_parser("ice", help="effect of the ice on the NAO, and who reports it")
    why = commands.add_parser("why", help="Experiment 4: what causes the errors")
    why.add_argument("tests", nargs="*", help="any of slow, many, warming, monthly, causes")
    commands.add_parser("observe", help="download the observations and reduce them")
    commands.add_parser("verdicts", help="Experiment 5: published claims, recalibrated")
    args = parser.parse_args()
    if args.command == "download":
        download(args.data, args.groups)
    elif args.command == "ensemble":
        for model in args.models or ("CESM2", *MODELS):
            save_ensemble(args.data, model, args.recent)
    elif args.command == "series":
        for experiment in args.experiments or EXPERIMENTS:
            save_series(args.data, experiment)
    elif args.command == "truth":
        truth_report(args.data, Path("outputs"))
    elif args.command == "trials":
        for model in args.models:
            run_trials(args.data, Path("outputs"), model, args.records, args.workers)
    elif args.command == "scores":
        trials_report(args.data, Path("outputs"))
    elif args.command == "persistence":
        persistence_report(args.data, Path("outputs"))
    elif args.command == "ice":
        ice_report(args.data, Path("outputs"))
    elif args.command == "why":
        failures_report(args.data, Path("outputs"), args.tests)
    elif args.command == "observe":
        save_observations(args.data)
    elif args.command == "verdicts":
        verdicts_report(args.data, Path("outputs"))
    else:
        status(args.data)
