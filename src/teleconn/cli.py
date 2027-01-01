"""Command line: fetch the data, reduce them to series and run the analyses."""

import argparse
from pathlib import Path

from teleconn.download import download, is_complete, read_manifest
from teleconn.ensembles import MODELS, save_ensemble
from teleconn.report import truth_report
from teleconn.series import EXPERIMENTS, save_series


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
    ensemble.add_argument("models", nargs="+", choices=("CESM2", *MODELS))
    commands.add_parser("status", help="show which data are present")
    reduce = commands.add_parser("series", help="reduce simulations to monthly regional series")
    reduce.add_argument("experiments", nargs="*", help=f"any of {', '.join(EXPERIMENTS)}")
    commands.add_parser("truth", help="Experiment 2: effects in the intervention experiments")
    args = parser.parse_args()
    if args.command == "download":
        download(args.data, args.groups)
    elif args.command == "ensemble":
        for model in args.models:
            save_ensemble(args.data, model)
    elif args.command == "series":
        for experiment in args.experiments or EXPERIMENTS:
            save_series(args.data, experiment)
    elif args.command == "truth":
        truth_report(args.data, Path("outputs"))
    else:
        status(args.data)
