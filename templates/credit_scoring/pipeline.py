#!/usr/bin/env python
"""
Credit Scoring Pipeline Template
=================================
Ready-to-use end-to-end credit scoring model development pipeline.
Based on the ML Asset Accelerator library.

Usage:
    python pipeline.py --config config.yaml --data path/to/data.csv

    # Or with pip-installed CLI:
    ml-asset-cli run --config config.yaml --data path/to/data.csv
"""
from __future__ import annotations
import argparse
import logging
import yaml
import pandas as pd
import numpy as np
from pathlib import Path

from ml_asset.config import MLAssetConfig
from ml_asset.utils import setup_logging
from ml_asset.eda import ModelEDA
from ml_asset.feature_selection import FeatureSelection
from ml_asset.feature_transformation import (
    VariableTransformation, Encoding, PercentileBinning,
    WoEBinningAutomated, WoETransformation
)
from ml_asset.model_tuning import ModelTuning
from ml_asset.validation import Validation
from ml_asset.model_interpretability import ReasonCode

logger = logging.getLogger(__name__)


def load_config(config_path: str) -> dict:
    """Load pipeline configuration from YAML."""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def run_pipeline(config: dict, data_path: str | None = None):
    """Execute the full credit scoring pipeline."""

    # Setup
    cfg = MLAssetConfig(
        output_dir=Path(config.get("output_dir", "./results")),
        random_state=config.get("random_state", 42),
        log_level=config.get("log_level", "INFO")
    )
    cfg.ensure_directories()
    setup_logging(cfg.log_level)

    # Optional MLflow tracking
    tracker = None
    if config.get("mlflow", {}).get("enabled", False):
        from ml_asset.integrations.mlflow_tracker import MLFlowTracker
        tracker = MLFlowTracker(
            tracking_uri=config["mlflow"]["tracking_uri"],
            experiment_name=config["mlflow"]["experiment_name"]
        )
        tracker.start_run(run_name="credit_scoring_pipeline")

    try:
        # ===== Step 1: Load Data =====
        logger.info("Step 1: Loading data...")
        data_cfg = config.get("data", {})
        path = data_path or data_cfg.get("train_path")
        data = pd.read_csv(path)
        target = data_cfg.get("target_column", "target")
        id_col = data_cfg.get("id_column", "id")
        logger.info(f"Data loaded: {data.shape}, Target: {target}")

        # ===== Step 2: EDA & Data Split =====
        logger.info("Step 2: EDA & Data Split...")
        eda_obj = ModelEDA()
        eda_cfg = config.get("eda", {})

        train, test = eda_obj.data_split(
            dataset=data.copy(),
            method=data_cfg.get("split_method", "stratify"),
            test_size=data_cfg.get("test_size", 0.25),
            strata=[target],
            random_state=cfg.random_state
        )
        logger.info(f"Train: {len(train)}, Test: {len(test)}")

        # Univariate Analysis
        categorical, continuous, var_list = ModelEDA.univariate_analysis(
            data=train.copy(), ID=id_col,
            missing_cutoff=eda_cfg.get("missing_cutoff", 10),
            n_levels=eda_cfg.get("n_levels", 20),
            perc_cutoff=eda_cfg.get("perc_cutoff", [5, 95])
        )

        # ===== Step 3: Imputation =====
        logger.info("Step 3: Missing Value Imputation...")
        imp_cfg = config.get("imputation", {})
        train_imputed, test_imputed = ModelEDA.impute(
            df_train=train, target=target, ID=id_col, df_test=test,
            method=imp_cfg.get("method", "mean"),
            strata=imp_cfg.get("knn_neighbors", 50)
        )

        # ===== Step 4: Outlier Treatment =====
        logger.info("Step 4: Outlier Treatment...")
        out_cfg = config.get("outlier", {})
        train_o, test_o, _, _ = ModelEDA.outlier_treatment(
            train_data=train_imputed, test_data=test_imputed,
            method=out_cfg.get("method", "cap_floor"),
            strata=out_cfg.get("strata", [0.05, 0.95])
        )

        # ===== Step 5: Feature Selection =====
        logger.info("Step 5: Feature Selection...")
        fs_cfg = config.get("feature_selection", {})
        fs_obj = FeatureSelection()

        var_list_pca, _ = fs_obj.pca(train_o, target, threshold=fs_cfg.get("pca_threshold", 40))
        selected_num_cols = var_list_pca['Important Variables'].tolist()

        # ===== Step 6: Feature Transformation (WoE) =====
        logger.info("Step 6: WoE Transformation...")
        trans_cfg = config.get("transformation", {})

        # Separate numeric and categorical
        selected_cat_cols = [c for c in train_o.columns if train_o[c].dtype == 'object' and c not in [target, id_col]]

        train_f = train_o[selected_num_cols + selected_cat_cols + [target]]
        test_f = test_o[selected_num_cols + selected_cat_cols + [target]]

        woe = WoETransformation(transformation_type=trans_cfg.get("woe_type", "Automated"), v_type="c", save=True)
        woe_train_num = woe.woe_transformation(train_f[selected_num_cols + [target]], monotonic=trans_cfg.get("monotonic", True), target=target)

        woe = WoETransformation(transformation_type=trans_cfg.get("woe_type", "Automated"), v_type="c", save=True)
        woe_test_num = woe.woe_transformation(train_f[selected_num_cols + [target]], test_f[selected_num_cols + [target]], monotonic=trans_cfg.get("monotonic", True), target=target)

        # ===== Step 7: Model Training =====
        logger.info("Step 7: Model Training (Grid Search)...")
        model_cfg = config.get("model", {}).get("hyperparameters", {}).get("gbm", {})

        model_train = woe_train_num[list(set(woe_train_num.columns) - set(selected_num_cols))]
        model_test = woe_test_num[list(set(woe_test_num.columns) - set(selected_num_cols))]
        model_train_y = train_f[target].reset_index(drop=True)
        model_test_y = test_f[target].reset_index(drop=True)

        model_train.replace([np.inf, -np.inf], 0, inplace=True)
        model_test.replace([np.inf, -np.inf], 0, inplace=True)

        out_df, model_list = ModelTuning.grid_search_gbm(
            model_train, model_test, model_train_y, model_test_y,
            **model_cfg, random_state=cfg.random_state,
            save_charts=config.get("validation", {}).get("save_charts", True)
        )

        # ===== Step 8: RFE =====
        if config.get("rfe", {}).get("enabled", True):
            logger.info("Step 8: Recursive Feature Elimination...")
            rfe_idx = config.get("rfe", {}).get("model_index", 1)
            result, selected_columns, model_object = ModelTuning.recursive_feature_elimination_ks(
                model_train, model_train_y, model_test, model_test_y, model_list[rfe_idx]
            )
            logger.info(f"Selected {len(selected_columns)} features after RFE")
        else:
            model_object = model_list[0]
            selected_columns = model_train.columns.tolist()

        # ===== Step 9: Validation =====
        logger.info("Step 9: Model Validation...")
        mv_object = Validation()
        csi_check = mv_object.calculate_csi(model_train, model_test, selected_columns)

        y_test_prob = pd.DataFrame(model_object.predict_proba(model_test[selected_columns])[:, 1], columns=["Probability"])
        y_test_prob["Target"] = list(model_test_y)
        y_train_prob = pd.DataFrame(model_object.predict_proba(model_train[selected_columns])[:, 1], columns=["Probability"])
        y_train_prob["Target"] = list(model_train_y)

        psi_score, _ = mv_object.calculate_psi(y_train_prob, y_test_prob)

        # Log to MLflow
        if tracker:
            tracker.log_params(model_cfg)
            tracker.log_validation_metrics(
                ks_train=float(out_df.iloc[0].get('Train_KS', 0)),
                ks_test=float(out_df.iloc[0].get('Test_KS', 0)),
                psi=float(psi_score) if isinstance(psi_score, (int, float)) else 0.0
            )
            tracker.log_model(model_object)

        # ===== Step 10: Monitoring (Optional) =====
        if config.get("monitoring", {}).get("evidently", {}).get("enabled", False):
            logger.info("Step 10: Generating monitoring reports...")
            from ml_asset.integrations.evidently_monitor import EvidentlyMonitor
            monitor = EvidentlyMonitor(reference_data=model_train, output_dir=cfg.output_dir / "monitoring")
            monitor.detect_data_drift(model_test)

        logger.info("Pipeline complete!")
        return model_object, selected_columns, out_df

    finally:
        if tracker:
            tracker.end_run()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Credit Scoring Pipeline")
    parser.add_argument("--config", type=str, default="config.yaml", help="Config file path")
    parser.add_argument("--data", type=str, default=None, help="Input data CSV path")
    args = parser.parse_args()

    config = load_config(args.config)
    run_pipeline(config, args.data)
