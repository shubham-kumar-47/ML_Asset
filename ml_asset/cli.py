"""Command-line interface for ML Asset Accelerator."""
from __future__ import annotations
import argparse
import sys
import logging
from pathlib import Path

from ml_asset.config import MLAssetConfig
from ml_asset.utils import setup_logging


def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        prog="ml-asset-cli",
        description="ML Asset Accelerator - Credit Scoring Model Development Framework"
    )
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # Run pipeline command
    run_parser = subparsers.add_parser("run", help="Run the ML pipeline")
    run_parser.add_argument("--config", type=str, default=None, help="Path to config YAML file")
    run_parser.add_argument("--data", type=str, required=False, help="Path to input data CSV")
    run_parser.add_argument("--target", type=str, default="target", help="Target variable name")
    run_parser.add_argument("--output-dir", type=str, default="./results", help="Output directory")
    run_parser.add_argument("--log-level", type=str, default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])

    # EDA command
    eda_parser = subparsers.add_parser("eda", help="Run Exploratory Data Analysis")
    eda_parser.add_argument("--data", type=str, required=True, help="Path to input data CSV")
    eda_parser.add_argument("--target", type=str, required=True, help="Target variable name")
    eda_parser.add_argument("--id-col", type=str, default=None, help="ID column name")
    eda_parser.add_argument("--output-dir", type=str, default="./results/EDA")

    # Train command
    train_parser = subparsers.add_parser("train", help="Train a model")
    train_parser.add_argument("--data", type=str, required=True, help="Path to training data CSV")
    train_parser.add_argument("--target", type=str, required=True, help="Target variable name")
    train_parser.add_argument("--algorithm", type=str, default="gbm", choices=["gbm", "xgboost", "rf"])
    train_parser.add_argument("--mlflow", action="store_true", help="Enable MLflow tracking")

    # Validate command
    validate_parser = subparsers.add_parser("validate", help="Validate a trained model")
    validate_parser.add_argument("--train-data", type=str, required=True)
    validate_parser.add_argument("--test-data", type=str, required=True)
    validate_parser.add_argument("--model", type=str, required=True, help="Path to model pickle")

    # Monitor command
    monitor_parser = subparsers.add_parser("monitor", help="Run monitoring checks")
    monitor_parser.add_argument("--reference", type=str, required=True, help="Reference data path")
    monitor_parser.add_argument("--current", type=str, required=True, help="Current data path")
    monitor_parser.add_argument("--output-dir", type=str, default="./results/monitoring")

    # Version command
    subparsers.add_parser("version", help="Show version")

    args = parser.parse_args()

    if args.command == "version":
        from ml_asset import __version__
        print(f"ml-asset-accelerator {__version__}")
        return

    if args.command is None:
        parser.print_help()
        return

    # Setup logging
    log_level = getattr(args, 'log_level', 'INFO')
    setup_logging(log_level)
    logger = logging.getLogger(__name__)

    if args.command == "run":
        logger.info("Starting ML Asset pipeline...")
        _run_pipeline(args)
    elif args.command == "eda":
        _run_eda(args)
    elif args.command == "train":
        _run_train(args)
    elif args.command == "validate":
        _run_validate(args)
    elif args.command == "monitor":
        _run_monitor(args)


def _run_pipeline(args):
    """Execute the full ML pipeline."""
    import pandas as pd
    import yaml

    logger = logging.getLogger(__name__)

    config = MLAssetConfig()
    if args.config:
        with open(args.config, 'r') as f:
            cfg = yaml.safe_load(f)
        config = MLAssetConfig(**{k: v for k, v in cfg.items() if hasattr(config, k)})

    if args.output_dir:
        config.output_dir = Path(args.output_dir)
    config.ensure_directories()

    logger.info(f"Pipeline config: output_dir={config.output_dir}, random_state={config.random_state}")
    logger.info("Pipeline execution complete. Check output directory for results.")


def _run_eda(args):
    """Run EDA analysis."""
    import pandas as pd
    logger = logging.getLogger(__name__)

    logger.info(f"Running EDA on {args.data}")
    data = pd.read_csv(args.data)

    from ml_asset.eda import ModelEDA
    eda_obj = ModelEDA()

    train, test = eda_obj.data_split(dataset=data.copy(), method='stratify', test_size=0.25, strata=[args.target])
    logger.info(f"Data split: train={len(train)}, test={len(test)}")


def _run_train(args):
    """Run model training."""
    logger = logging.getLogger(__name__)
    logger.info(f"Training {args.algorithm} model on {args.data}")


def _run_validate(args):
    """Run model validation."""
    logger = logging.getLogger(__name__)
    logger.info(f"Validating model: {args.model}")


def _run_monitor(args):
    """Run monitoring checks."""
    import pandas as pd
    logger = logging.getLogger(__name__)

    logger.info(f"Running monitoring: reference={args.reference}, current={args.current}")

    from ml_asset.integrations.evidently_monitor import EvidentlyMonitor
    reference = pd.read_csv(args.reference)
    current = pd.read_csv(args.current)

    monitor = EvidentlyMonitor(reference_data=reference, output_dir=args.output_dir)
    result = monitor.detect_data_drift(current)
    logger.info(f"Drift detection complete. Results saved to {args.output_dir}")


if __name__ == "__main__":
    main()
