"""Generate an example or evaluate two disjoint chronological windows."""
import argparse
import json
from pathlib import Path

from ..config import BuyerPopulation, ProspectParams
from .data import load_history, parse_week
from .evaluate import predict, write_report
from .example import generate_example


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    example = sub.add_parser("example")
    example.add_argument("directory", type=Path)
    example.add_argument("--seed", type=int, default=17)
    run = sub.add_parser("run")
    run.add_argument("directory", type=Path)
    run.add_argument("--start", type=parse_week, required=True)
    run.add_argument("--split", type=parse_week, required=True)
    run.add_argument("--end", type=parse_week, required=True)
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--replicates", type=int, default=32)
    run.add_argument("--seed", type=int, default=100)
    run.add_argument("--period", choices=("calibration", "validation", "both"),
                     default="calibration", help="Keep validation sealed during parameter selection")
    run.add_argument("--parameters", type=Path,
                     help="JSON with population and prospect dictionaries (chosen on training only)")
    args = parser.parse_args()
    if args.command == "example":
        start, split, end = generate_example(args.directory, seed=args.seed)
        print(f"--start {start} --split {split} --end {end}")
        return
    if not args.start < args.split < args.end or args.replicates < 2 or args.seed < 0:
        parser.error("Require start < split < end, replicates >= 2 and seed >= 0")
    parameters = json.loads(args.parameters.read_text(encoding="utf-8")) if args.parameters else {}
    if set(parameters) - {"population", "prospect"}:
        parser.error("Unexpected parameter section")
    population = BuyerPopulation(**parameters.get("population", {}))
    prospect = ProspectParams(**parameters.get("prospect", {}))
    history = load_history(args.directory)
    for name, start, end, seed in (
        ("calibration", args.start, args.split, args.seed),
        ("validation", args.split, args.end, args.seed + args.replicates),
    ):
        if args.period not in (name, "both"):
            continue
        window = history.window(start, end, population=population, prospect=prospect)
        seeds = tuple(range(seed, seed + args.replicates))
        prediction = predict(window, seeds)
        metadata = write_report(args.output / name, window, seeds, prediction,
                                history.observed(window))
        print(f"{name}: {metadata['units']} units; "
              f"weekly sales MAE={metadata['errors']['weekly_sales']['mae']:.3f}")


if __name__ == "__main__":
    main()
