"""Phase 0 command-line entry points."""

import argparse
import json

from robust_hedging.models.gbm import GBMParameters
from robust_hedging.validation.gbm_reference import validate_gbm_reference


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="robust-hedging")
    subparsers = parser.add_subparsers(dest="command", required=True)
    validate = subparsers.add_parser("validate-gbm", help="run the Phase 0 GBM reference")
    validate.add_argument("--s0", type=float, default=100.0)
    validate.add_argument("--strike", type=float, default=100.0)
    validate.add_argument("--maturity", type=float, default=0.25)
    validate.add_argument("--rate", type=float, default=0.0)
    validate.add_argument("--dividend-yield", type=float, default=0.0)
    validate.add_argument("--sigma", type=float, default=0.2)
    validate.add_argument("--paths", type=int, default=100_000)
    validate.add_argument("--steps", type=int, default=21)
    validate.add_argument("--seed", type=int, default=20260827)
    validate.add_argument("--maximum-standard-errors", type=float, default=4.0)
    return parser


def main() -> None:
    """Execute a command and return a non-zero status on failed validation."""
    args = _parser().parse_args()
    if args.command == "validate-gbm":
        report = validate_gbm_reference(
            GBMParameters(
                s0=args.s0,
                r=args.rate,
                q=args.dividend_yield,
                sigma=args.sigma,
                maturity=args.maturity,
            ),
            strike=args.strike,
            n_paths=args.paths,
            n_steps=args.steps,
            seed=args.seed,
            maximum_standard_errors=args.maximum_standard_errors,
        )
        print(json.dumps(report.to_dict(), indent=2, sort_keys=True))
        if not report.passed:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
