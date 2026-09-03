"""Reproducible command-line validation entry points."""

import argparse
import json
from pathlib import Path

from robust_hedging.derivatives.contracts import UpAndOutCall
from robust_hedging.evaluation.final_evaluation import run_frozen_final_evaluation
from robust_hedging.evaluation.final_manifest import write_frozen_final_manifest
from robust_hedging.evaluation.final_preparation import prepare_final_strategy_artifacts
from robust_hedging.models.bates import BatesParameters
from robust_hedging.models.gbm import GBMParameters
from robust_hedging.models.heston import HestonParameters
from robust_hedging.models.regime_switching import (
    RegimeStateParameters,
    RegimeSwitchingParameters,
)
from robust_hedging.reporting.report import build_report
from robust_hedging.validation.bates import validate_bates
from robust_hedging.validation.gbm_reference import validate_gbm_reference
from robust_hedging.validation.phase_eight import frozen_development_trials, validate_phase_eight
from robust_hedging.validation.phase_five import validate_phase_five
from robust_hedging.validation.phase_nine import run_frozen_phase_nine
from robust_hedging.validation.phase_one import validate_phase_one
from robust_hedging.validation.phase_seven import validate_phase_seven
from robust_hedging.validation.phase_six import validate_phase_six
from robust_hedging.validation.phase_three import validate_phase_three
from robust_hedging.validation.phase_two import validate_phase_two
from robust_hedging.validation.regime import validate_regime_switching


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
    phase_one = subparsers.add_parser(
        "validate-phase-one", help="run the frozen Phase 1 validation laboratory"
    )
    phase_one.add_argument("--s0", type=float, default=100.0)
    phase_one.add_argument("--strike", type=float, default=100.0)
    phase_one.add_argument("--maturity", type=float, default=0.25)
    phase_one.add_argument("--rate", type=float, default=0.0)
    phase_one.add_argument("--sigma", type=float, default=0.2)
    phase_one.add_argument("--paths", type=int, default=30_000)
    phase_one.add_argument("--max-steps", type=int, default=126)
    phase_one.add_argument("--seed", type=int, default=20260828)
    phase_one.add_argument("--maximum-standard-errors", type=float, default=4.0)
    phase_two = subparsers.add_parser(
        "validate-phase-two", help="run the frozen Phase 2 barrier validation laboratory"
    )
    phase_two.add_argument("--s0", type=float, default=100.0)
    phase_two.add_argument("--strike", type=float, default=100.0)
    phase_two.add_argument("--barrier", type=float, default=120.0)
    phase_two.add_argument("--maturity", type=float, default=0.25)
    phase_two.add_argument("--rate", type=float, default=0.0)
    phase_two.add_argument("--sigma", type=float, default=0.2)
    phase_two.add_argument("--paths", type=int, default=30_000)
    phase_two.add_argument("--max-steps", type=int, default=252)
    phase_two.add_argument("--seed", type=int, default=20260902)
    heston = subparsers.add_parser(
        "validate-heston", help="run the frozen Phase 3 Heston validation laboratory"
    )
    heston.add_argument("--paths", type=int, default=30_000)
    heston.add_argument("--max-steps", type=int, default=252)
    heston.add_argument("--seed", type=int, default=20260903)
    bates = subparsers.add_parser("validate-bates", help="run the frozen Phase 4 Bates validation")
    bates.add_argument("--paths", type=int, default=30_000)
    bates.add_argument("--steps", type=int, default=63)
    bates.add_argument("--seed", type=int, default=20260904)
    regime = subparsers.add_parser(
        "validate-regime", help="run the frozen Phase 4 regime validation"
    )
    regime.add_argument("--paths", type=int, default=30_000)
    regime.add_argument("--steps", type=int, default=63)
    regime.add_argument("--seed", type=int, default=20260905)
    phase_five = subparsers.add_parser(
        "validate-minimum-variance", help="run the frozen Phase 5 development benchmark"
    )
    phase_five.add_argument("--training-paths", type=int, default=20_000)
    phase_five.add_argument("--selection-paths", type=int, default=10_000)
    phase_five.add_argument("--evaluation-paths", type=int, default=20_000)
    phase_five.add_argument("--steps", type=int, default=63)
    phase_six = subparsers.add_parser(
        "validate-nominal-neural", help="run the frozen Phase 6 nominal neural smoke"
    )
    phase_six.add_argument("--training-paths", type=int, default=2048)
    phase_six.add_argument("--evaluation-paths", type=int, default=5000)
    phase_six.add_argument("--steps", type=int, default=21)
    phase_six.add_argument("--updates", type=int, default=120)
    phase_seven = subparsers.add_parser(
        "validate-robust-neural", help="run the frozen Phase 7 equal-budget comparison"
    )
    phase_seven.add_argument("--evaluation-paths", type=int, default=5000)
    phase_seven.add_argument("--steps", type=int, default=21)
    phase_seven.add_argument("--updates", type=int, default=120)
    phase_eight = subparsers.add_parser(
        "run-development-study", help="run the frozen Phase 8 bounded development study"
    )
    phase_eight.add_argument("--training-paths-per-environment", type=int, default=256)
    phase_eight.add_argument("--minibatch-per-environment", type=int, default=64)
    phase_eight.add_argument("--evaluation-paths", type=int, default=2000)
    phase_nine = subparsers.add_parser(
        "confirm-phase-nine", help="perform the one-time frozen Phase 9 confirmation"
    )
    phase_nine.add_argument("--acknowledge-one-time-use", action="store_true")
    phase_ten = subparsers.add_parser(
        "generate-final-manifest", help="generate the frozen Phase 10 manifest without paths"
    )
    phase_ten.add_argument("--acknowledge-research-freeze", action="store_true")
    subparsers.add_parser(
        "prepare-final-strategies", help="prepare frozen strategies without final access"
    )
    phase_eleven = subparsers.add_parser(
        "run-final-evaluation", help="perform the one-time frozen Phase 11 evaluation"
    )
    phase_eleven.add_argument("--unlock-final-suite", action="store_true")
    report = subparsers.add_parser(
        "build-report", help="build Phase 13 assets from immutable final artifacts"
    )
    report.add_argument("--no-compile", action="store_true")
    return parser


def main() -> None:
    """Execute a command and return a non-zero status on failed validation."""
    args = _parser().parse_args()
    if args.command == "validate-gbm":
        gbm_report = validate_gbm_reference(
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
        print(json.dumps(gbm_report.to_dict(), indent=2, sort_keys=True))
        if not gbm_report.passed:
            raise SystemExit(1)
    elif args.command == "validate-phase-one":
        phase_one_report = validate_phase_one(
            GBMParameters(
                s0=args.s0,
                r=args.rate,
                q=0.0,
                sigma=args.sigma,
                maturity=args.maturity,
            ),
            strike=args.strike,
            n_paths=args.paths,
            max_steps=args.max_steps,
            seed=args.seed,
            maximum_standard_errors=args.maximum_standard_errors,
        )
        print(json.dumps(phase_one_report.to_dict(), indent=2, sort_keys=True))
        if not phase_one_report.passed:
            raise SystemExit(1)
    elif args.command == "validate-phase-two":
        maturity = args.maturity
        phase_two_report = validate_phase_two(
            GBMParameters(
                s0=args.s0,
                r=args.rate,
                q=0.0,
                sigma=args.sigma,
                maturity=maturity,
            ),
            UpAndOutCall(
                strike=args.strike,
                barrier=args.barrier,
                maturity=maturity,
            ),
            n_paths=args.paths,
            max_steps=args.max_steps,
            seed=args.seed,
        )
        print(json.dumps(phase_two_report.to_dict(), indent=2, sort_keys=True))
        if not phase_two_report.passed:
            raise SystemExit(1)
    elif args.command == "validate-heston":
        heston_report = validate_phase_three(
            HestonParameters(
                s0=100.0,
                v0=0.04,
                r=0.0,
                q=0.0,
                kappa=2.0,
                theta=0.04,
                xi=0.5,
                rho=-0.7,
                maturity=0.25,
            ),
            strike=100.0,
            n_paths=args.paths,
            max_steps=args.max_steps,
            seed=args.seed,
        )
        print(json.dumps(heston_report.to_dict(), indent=2, sort_keys=True))
        if not heston_report.passed:
            raise SystemExit(1)
    elif args.command == "validate-bates":
        bates_report = validate_bates(
            BatesParameters(
                heston=HestonParameters(
                    s0=100.0,
                    v0=0.04,
                    r=0.0,
                    q=0.0,
                    kappa=2.0,
                    theta=0.04,
                    xi=0.5,
                    rho=-0.7,
                    maturity=0.25,
                ),
                jump_intensity=1.0,
                mean_log_jump=-0.08,
                jump_volatility=0.12,
            ),
            strike=100.0,
            n_paths=args.paths,
            n_steps=args.steps,
            seed=args.seed,
        )
        print(json.dumps(bates_report.to_dict(), indent=2, sort_keys=True))
        if not bates_report.passed:
            raise SystemExit(1)
    elif args.command == "validate-regime":
        regime_report = validate_regime_switching(
            RegimeSwitchingParameters(
                s0=100.0,
                r=0.0,
                q=0.0,
                maturity=0.25,
                low=RegimeStateParameters(v0=0.0225, kappa=3.0, theta=0.0225, xi=0.3, rho=-0.5),
                high=RegimeStateParameters(v0=0.09, kappa=1.5, theta=0.09, xi=0.8, rho=-0.8),
                transition_matrix=((0.98, 0.02), (0.05, 0.95)),
                initial_high_probability=0.2,
            ),
            n_paths=args.paths,
            n_steps=args.steps,
            seed=args.seed,
        )
        print(json.dumps(regime_report.to_dict(), indent=2, sort_keys=True))
        if not regime_report.passed:
            raise SystemExit(1)
    elif args.command == "validate-minimum-variance":
        phase_five_report = validate_phase_five(
            n_training_paths=args.training_paths,
            n_selection_paths=args.selection_paths,
            n_evaluation_paths=args.evaluation_paths,
            n_steps=args.steps,
            training_seed=20260906,
            ridge_selection_seed=20260907,
            stability_seed=20260908,
            evaluation_seeds={
                "nominal_heston": 20260920,
                "heston_in_range": 20260921,
                "heston_corner": 20260922,
                "development_bates": 20260923,
                "development_regime": 20260924,
            },
        )
        print(json.dumps(phase_five_report.to_dict(), indent=2, sort_keys=True))
        if not phase_five_report.passed:
            raise SystemExit(1)
    elif args.command == "validate-nominal-neural":
        phase_six_report = validate_phase_six(
            n_steps=args.steps,
            n_training_paths=args.training_paths,
            n_evaluation_paths=args.evaluation_paths,
            updates=args.updates,
            batch_size=512,
            learning_rate=0.002,
            cost_rate=0.0005,
            policy_seeds=(20261011, 20261012, 20261013),
            training_path_seeds=(20261001, 20261002, 20261003),
            evaluation_seeds={
                "nominal_heston": 20261020,
                "heston_in_range": 20261021,
                "heston_corner": 20261022,
                "development_bates": 20261023,
                "development_regime": 20261024,
            },
            overfit_seed=20261030,
        )
        print(json.dumps(phase_six_report.to_dict(), indent=2, sort_keys=True))
        if not phase_six_report.passed:
            raise SystemExit(1)
    elif args.command == "validate-robust-neural":
        phase_seven_report = validate_phase_seven(
            n_steps=args.steps,
            updates=args.updates,
            learning_rate=0.002,
            cost_rate=0.0005,
            nominal_paths=2048,
            robust_environments=4,
            robust_paths_per_environment=512,
            nominal_batch_size=512,
            robust_batch_size_per_environment=128,
            beta=1.0,
            model_seeds=(20261111, 20261112, 20261113),
            nominal_path_seeds=(20261101, 20261102, 20261103),
            sampler_seeds=(20261121, 20261122, 20261123),
            robust_path_seeds=(
                (20261141, 20261142, 20261143, 20261144),
                (20261145, 20261146, 20261147, 20261148),
                (20261149, 20261150, 20261151, 20261152),
            ),
            evaluation_seeds={
                "nominal_heston": 20261160,
                "heston_in_range": 20261161,
                "heston_corner": 20261162,
                "development_bates": 20261163,
                "development_regime": 20261164,
            },
            n_evaluation_paths=args.evaluation_paths,
        )
        print(json.dumps(phase_seven_report.to_dict(), indent=2, sort_keys=True))
        if not phase_seven_report.passed:
            raise SystemExit(1)
    elif args.command == "run-development-study":
        phase_eight_report = validate_phase_eight(
            trials=frozen_development_trials(),
            model_seed=20261211,
            sampler_seed=20261201,
            robust_path_seeds=(20261221, 20261222, 20261223, 20261224),
            evaluation_seeds={
                "nominal_heston": 20261230,
                "heston_in_range": 20261231,
                "heston_corner": 20261232,
                "development_bates": 20261233,
                "development_regime": 20261234,
            },
            paths_per_training_environment=args.training_paths_per_environment,
            minibatch_per_environment=args.minibatch_per_environment,
            n_evaluation_paths=args.evaluation_paths,
            evaluation_cost_rate=0.0005,
        )
        print(json.dumps(phase_eight_report.to_dict(), indent=2, sort_keys=True))
        if not phase_eight_report.passed:
            raise SystemExit(1)
    elif args.command == "confirm-phase-nine":
        if not args.acknowledge_one_time_use:
            raise SystemExit("confirmation requires --acknowledge-one-time-use")
        phase_nine_report = run_frozen_phase_nine(Path.cwd())
        print(json.dumps(phase_nine_report.to_dict(), indent=2, sort_keys=True))
        if not phase_nine_report.passed:
            raise SystemExit(1)
    elif args.command == "generate-final-manifest":
        if not args.acknowledge_research_freeze:
            raise SystemExit("manifest generation requires --acknowledge-research-freeze")
        manifest, manifest_hash = write_frozen_final_manifest(Path.cwd())
        print(
            json.dumps(
                {
                    "environment_count": len(manifest.environments),
                    "manifest_sha256": manifest_hash,
                    "path_simulation_performed": False,
                    "policy_evaluation_performed": False,
                },
                indent=2,
                sort_keys=True,
            )
        )
    elif args.command == "prepare-final-strategies":
        print(json.dumps(prepare_final_strategy_artifacts(Path.cwd()), indent=2, sort_keys=True))
    elif args.command == "run-final-evaluation":
        if not args.unlock_final_suite:
            raise SystemExit("final evaluation requires --unlock-final-suite")
        results = run_frozen_final_evaluation(Path.cwd())
        print(json.dumps(results["headline"], indent=2, sort_keys=True))
    elif args.command == "build-report":
        print(
            json.dumps(
                build_report(Path.cwd(), compile_pdf=not args.no_compile),
                indent=2,
                sort_keys=True,
            )
        )


if __name__ == "__main__":
    main()
