"""MCP Resource definitions for ML Asset Accelerator."""
from __future__ import annotations
import json
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


def register_resources(server):
    """Register MCP resources with the server."""
    from mcp.types import Resource, TextContent
    
    @server.list_resources()
    async def list_resources() -> list[Resource]:
        return [
            Resource(
                uri="ml-asset://config/pipeline",
                name="Pipeline Configuration",
                description="Current ML pipeline configuration including model parameters, data settings, and monitoring config.",
                mimeType="application/json"
            ),
            Resource(
                uri="ml-asset://metrics/latest",
                name="Latest Model Metrics",
                description="Most recent model performance metrics (KS, AUC, Gini, PSI, CSI).",
                mimeType="application/json"
            ),
            Resource(
                uri="ml-asset://model/info",
                name="Model Information",
                description="Information about the currently trained model including features, parameters, and validation results.",
                mimeType="application/json"
            ),
            Resource(
                uri="ml-asset://docs/api",
                name="API Documentation",
                description="ML Asset Accelerator API documentation and usage examples.",
                mimeType="text/markdown"
            )
        ]
    
    @server.read_resource()
    async def read_resource(uri: str) -> str:
        if uri == "ml-asset://config/pipeline":
            return _get_pipeline_config()
        elif uri == "ml-asset://metrics/latest":
            return _get_latest_metrics()
        elif uri == "ml-asset://model/info":
            return _get_model_info()
        elif uri == "ml-asset://docs/api":
            return _get_api_docs()
        else:
            return json.dumps({"error": f"Unknown resource: {uri}"})


def _get_pipeline_config() -> str:
    """Get current pipeline configuration."""
    config_path = Path("./templates/credit_scoring/config.yaml")
    if config_path.exists():
        return config_path.read_text()
    return json.dumps({"message": "No pipeline config found. Create one at templates/credit_scoring/config.yaml"})


def _get_latest_metrics() -> str:
    """Get latest model metrics."""
    try:
        import mlflow
        experiment = mlflow.get_experiment_by_name("credit-scoring")
        if experiment:
            runs = mlflow.search_runs(experiment_ids=[experiment.experiment_id], max_results=1)
            if len(runs) > 0:
                return runs.iloc[0].to_json()
    except (ImportError, Exception):
        pass
    
    # Fallback: check local results
    results_dir = Path("./results/Model Tuning")
    if results_dir.exists():
        files = list(results_dir.glob("*.xlsx"))
        return json.dumps({"message": "Metrics available in local files", "files": [f.name for f in files]})
    
    return json.dumps({"message": "No metrics available. Run the pipeline first."})


def _get_model_info() -> str:
    """Get information about the trained model."""
    model_path = Path("./results/model.pkl")
    if model_path.exists():
        import pickle
        with open(model_path, 'rb') as f:
            model = pickle.load(f)
        
        info = {
            "model_type": type(model).__name__,
            "parameters": model.get_params() if hasattr(model, 'get_params') else {},
            "n_features": model.n_features_in_ if hasattr(model, 'n_features_in_') else "unknown",
            "feature_importances": dict(zip(
                model.feature_names_in_.tolist() if hasattr(model, 'feature_names_in_') else [],
                model.feature_importances_.tolist() if hasattr(model, 'feature_importances_') else []
            ))
        }
        return json.dumps(info, default=str)
    
    return json.dumps({"message": "No model found. Train a model first."})


def _get_api_docs() -> str:
    """Get API documentation."""
    return '''# ML Asset Accelerator - API Reference

## Core Modules

### EDA (ml_asset.eda)
- `ModelEDA.data_split(dataset, method, test_size, strata)` - Split data
- `ModelEDA.univariate_analysis(data, ID, missing_cutoff)` - Univariate stats
- `ModelEDA.impute(df_train, target, ID, df_test, method)` - Impute missing values
- `ModelEDA.outlier_treatment(train_data, test_data, method, strata)` - Treat outliers

### Feature Selection (ml_asset.feature_selection)
- `FeatureSelection.pca(data, target, threshold)` - PCA variable reduction
- `FeatureSelection.vif_fun(data, target, threshold)` - VIF calculation
- `FeatureSelection.varclus_iv(data, target, max_eigval, max_cluster)` - Variable clustering

### Feature Transformation (ml_asset.feature_transformation)
- `VariableTransformation(train, test)` - Basic transformations
- `Encoding()` - One-hot encoding
- `WoEBinningAutomated(v_type)` - Automated WoE binning
- `WoETransformation(transformation_type, v_type)` - WoE transformation

### Model Tuning (ml_asset.model_tuning)
- `ModelTuning.grid_search_gbm(...)` - GBM hyperparameter search
- `ModelTuning.grid_search_xgboost(...)` - XGBoost hyperparameter search
- `ModelTuning.recursive_feature_elimination_ks(...)` - RFE with KS

### Validation (ml_asset.validation)
- `Validation.calculate_csi(train, test, columns)` - CSI check
- `Validation.calculate_psi(train_prob, test_prob)` - PSI calculation

### Integrations
- `MLFlowTracker` - MLflow experiment tracking
- `EvidentlyMonitor` - Data drift & model monitoring
- `GrafanaDashboardManager` - Grafana dashboard management

## MCP Tools
- `run_eda` - Run full EDA pipeline
- `feature_selection` - Select optimal features
- `train_model` - Train with grid search
- `validate_model` - Model validation (PSI/CSI/KS)
- `check_drift` - Data drift detection
- `generate_report` - Interpretability report
- `get_metrics` - MLflow metrics retrieval
- `woe_transform` - WoE transformation
- `pipeline_status` - Check pipeline progress
'''
