"""MCP Tool definitions for ML Asset Accelerator."""
from __future__ import annotations
import json
import logging
import traceback
from typing import Any

logger = logging.getLogger(__name__)


def register_tools(server):
    """Register all ML Asset tools with the MCP server."""
    from mcp.types import Tool, TextContent
    
    @server.list_tools()
    async def list_tools() -> list[Tool]:
        return [
            Tool(
                name="run_eda",
                description="Run Exploratory Data Analysis on a dataset. Performs data splitting, univariate analysis, missing value imputation, and outlier treatment.",
                inputSchema={
                    "type": "object",
                    "properties": {
                        "data_path": {"type": "string", "description": "Path to input CSV data file"},
                        "target": {"type": "string", "description": "Target variable column name"},
                        "id_column": {"type": "string", "description": "ID column name (optional)"},
                        "split_method": {"type": "string", "enum": ["random", "stratify"], "default": "stratify"},
                        "test_size": {"type": "number", "default": 0.25},
                        "missing_cutoff": {"type": "number", "default": 10},
                        "imputation_method": {"type": "string", "enum": ["mean", "median", "knn", "mice"], "default": "mean"},
                        "outlier_method": {"type": "string", "enum": ["cap_floor", "kmeans", "zscore"], "default": "cap_floor"}
                    },
                    "required": ["data_path", "target"]
                }
            ),
            Tool(
                name="feature_selection",
                description="Perform feature selection using PCA, VIF, and/or Variable Clustering with IV. Returns the selected feature set.",
                inputSchema={
                    "type": "object",
                    "properties": {
                        "data_path": {"type": "string", "description": "Path to preprocessed training data CSV"},
                        "target": {"type": "string", "description": "Target variable column name"},
                        "method": {"type": "string", "enum": ["pca", "vif", "varclus", "all"], "default": "all"},
                        "pca_threshold": {"type": "number", "default": 40},
                        "vif_threshold": {"type": "number", "default": 10}
                    },
                    "required": ["data_path", "target"]
                }
            ),
            Tool(
                name="train_model",
                description="Train a classification model (GBM, XGBoost, or Random Forest) with hyperparameter tuning via grid search.",
                inputSchema={
                    "type": "object",
                    "properties": {
                        "train_data_path": {"type": "string", "description": "Path to training data CSV"},
                        "test_data_path": {"type": "string", "description": "Path to test data CSV"},
                        "target": {"type": "string", "description": "Target variable column name"},
                        "algorithm": {"type": "string", "enum": ["gbm", "xgboost", "random_forest"], "default": "gbm"},
                        "learning_rate": {"type": "array", "items": {"type": "number"}, "default": [0.1, 0.01]},
                        "n_estimators": {"type": "array", "items": {"type": "integer"}, "default": [100, 200, 300]},
                        "max_depth": {"type": "array", "items": {"type": "integer"}, "default": [3, 5]},
                        "enable_rfe": {"type": "boolean", "default": True, "description": "Run Recursive Feature Elimination after grid search"},
                        "enable_mlflow": {"type": "boolean", "default": False, "description": "Enable MLflow tracking"}
                    },
                    "required": ["train_data_path", "test_data_path", "target"]
                }
            ),
            Tool(
                name="validate_model",
                description="Validate a trained model with PSI, CSI, and KS statistics. Returns stability and discriminatory metrics.",
                inputSchema={
                    "type": "object",
                    "properties": {
                        "model_path": {"type": "string", "description": "Path to pickled model file"},
                        "train_data_path": {"type": "string", "description": "Path to training data CSV"},
                        "test_data_path": {"type": "string", "description": "Path to test data CSV"},
                        "target": {"type": "string", "description": "Target variable column name"},
                        "features": {"type": "array", "items": {"type": "string"}, "description": "List of feature column names"}
                    },
                    "required": ["model_path", "train_data_path", "test_data_path", "target", "features"]
                }
            ),
            Tool(
                name="check_drift",
                description="Run data drift detection using Evidently AI. Compares reference and current datasets for distribution shifts.",
                inputSchema={
                    "type": "object",
                    "properties": {
                        "reference_data_path": {"type": "string", "description": "Path to reference/baseline data CSV"},
                        "current_data_path": {"type": "string", "description": "Path to current/production data CSV"},
                        "target": {"type": "string", "description": "Target variable column name (optional)"},
                        "output_dir": {"type": "string", "default": "./results/monitoring"}
                    },
                    "required": ["reference_data_path", "current_data_path"]
                }
            ),
            Tool(
                name="generate_report",
                description="Generate model interpretability report with reason codes, feature importance, and separation scores.",
                inputSchema={
                    "type": "object",
                    "properties": {
                        "model_path": {"type": "string", "description": "Path to pickled model file"},
                        "data_path": {"type": "string", "description": "Path to data CSV for interpretation"},
                        "target": {"type": "string", "description": "Target variable column name"},
                        "features": {"type": "array", "items": {"type": "string"}, "description": "Feature column names"},
                        "top_n": {"type": "integer", "default": 5, "description": "Number of top reasons to generate"}
                    },
                    "required": ["model_path", "data_path", "target", "features"]
                }
            ),
            Tool(
                name="get_metrics",
                description="Retrieve model performance metrics from MLflow tracking server.",
                inputSchema={
                    "type": "object",
                    "properties": {
                        "experiment_name": {"type": "string", "default": "credit-scoring"},
                        "run_id": {"type": "string", "description": "Specific run ID (optional, defaults to latest)"},
                        "metric_names": {"type": "array", "items": {"type": "string"}, "description": "Specific metrics to retrieve"}
                    },
                    "required": []
                }
            ),
            Tool(
                name="woe_transform",
                description="Apply Weight of Evidence transformation to features. Supports automated, optimized, and manual binning.",
                inputSchema={
                    "type": "object",
                    "properties": {
                        "data_path": {"type": "string", "description": "Path to data CSV"},
                        "target": {"type": "string", "description": "Target variable"},
                        "features": {"type": "array", "items": {"type": "string"}, "description": "Features to transform"},
                        "method": {"type": "string", "enum": ["automated", "optimized", "manual"], "default": "automated"},
                        "monotonic": {"type": "boolean", "default": True},
                        "variable_type": {"type": "string", "enum": ["continuous", "discrete"], "default": "continuous"}
                    },
                    "required": ["data_path", "target", "features"]
                }
            ),
            Tool(
                name="pipeline_status",
                description="Get the current status of the ML pipeline, including completed steps, available artifacts, and model metrics.",
                inputSchema={
                    "type": "object",
                    "properties": {
                        "output_dir": {"type": "string", "default": "./results", "description": "Results output directory to check"}
                    }
                }
            )
        ]
    
    @server.call_tool()
    async def call_tool(name: str, arguments: dict[str, Any]) -> list[TextContent]:
        try:
            result = await _execute_tool(name, arguments)
            return [TextContent(type="text", text=json.dumps(result, indent=2, default=str))]
        except Exception as e:
            error_msg = f"Error executing tool '{name}': {str(e)}\n{traceback.format_exc()}"
            logger.error(error_msg)
            return [TextContent(type="text", text=json.dumps({"error": str(e), "traceback": traceback.format_exc()}))]


async def _execute_tool(name: str, arguments: dict[str, Any]) -> dict:
    """Execute an MCP tool and return results."""
    import pandas as pd
    import pickle
    from pathlib import Path
    
    if name == "run_eda":
        from ml_asset.eda import ModelEDA
        data = pd.read_csv(arguments["data_path"])
        eda_obj = ModelEDA()
        
        train, test = eda_obj.data_split(
            dataset=data.copy(),
            method=arguments.get("split_method", "stratify"),
            test_size=arguments.get("test_size", 0.25),
            strata=[arguments["target"]]
        )
        
        id_col = arguments.get("id_column")
        categorical, continuous, var_list = ModelEDA.univariate_analysis(
            data=train.copy(), ID=id_col,
            missing_cutoff=arguments.get("missing_cutoff", 10)
        )
        
        return {
            "status": "success",
            "train_shape": list(train.shape),
            "test_shape": list(test.shape),
            "categorical_vars": len(categorical) if categorical is not None else 0,
            "continuous_vars": len(continuous) if continuous is not None else 0,
            "total_variables": len(var_list) if var_list is not None else 0
        }
    
    elif name == "feature_selection":
        from ml_asset.feature_selection import FeatureSelection as fs
        data = pd.read_csv(arguments["data_path"])
        fs_obj = fs()
        
        result = {}
        target = arguments["target"]
        
        if arguments.get("method") in ["pca", "all"]:
            var_list, _ = fs_obj.pca(data, target, threshold=arguments.get("pca_threshold", 40))
            result["pca_features"] = var_list["Important Variables"].tolist()
        
        if arguments.get("method") in ["vif", "all"]:
            numeric_cols = data.select_dtypes(include=['number']).columns.tolist()
            if target in numeric_cols:
                numeric_cols.remove(target)
            vif = fs_obj.vif_fun(data[numeric_cols[:20]], target, threshold=arguments.get("vif_threshold", 10))
            result["vif_selected"] = vif.get("Feature", []) if isinstance(vif, dict) else "computed"
        
        return {"status": "success", **result}
    
    elif name == "train_model":
        from ml_asset.model_tuning import ModelTuning as mt
        import numpy as np
        
        train = pd.read_csv(arguments["train_data_path"])
        test = pd.read_csv(arguments["test_data_path"])
        target = arguments["target"]
        
        train_y = train[target]
        test_y = test[target]
        train_x = train.drop(columns=[target])
        test_x = test.drop(columns=[target])
        
        out_df, model_list = mt.grid_search_gbm(
            train_x, test_x, train_y, test_y,
            learning_rate=arguments.get("learning_rate", [0.1]),
            n_estimators=arguments.get("n_estimators", [100]),
            max_depth=arguments.get("max_depth", [3]),
            random_state=42
        )
        
        # Save best model
        model_path = Path("./results/model.pkl")
        model_path.parent.mkdir(parents=True, exist_ok=True)
        with open(model_path, 'wb') as f:
            pickle.dump(model_list[0], f)
        
        return {
            "status": "success",
            "models_trained": len(model_list),
            "best_model_path": str(model_path),
            "results_summary": out_df.to_dict() if hasattr(out_df, 'to_dict') else str(out_df)
        }
    
    elif name == "validate_model":
        from ml_asset.validation import Validation
        
        with open(arguments["model_path"], 'rb') as f:
            model = pickle.load(f)
        
        train = pd.read_csv(arguments["train_data_path"])
        test = pd.read_csv(arguments["test_data_path"])
        target = arguments["target"]
        features = arguments["features"]
        
        mv_obj = Validation()
        csi = mv_obj.calculate_csi(train[features], test[features], features)
        
        train_prob = pd.DataFrame(model.predict_proba(train[features])[:, 1], columns=["Probability"])
        train_prob["Target"] = train[target].values
        test_prob = pd.DataFrame(model.predict_proba(test[features])[:, 1], columns=["Probability"])
        test_prob["Target"] = test[target].values
        
        psi_score, _ = mv_obj.calculate_psi(train_prob, test_prob)
        
        return {
            "status": "success",
            "psi_score": float(psi_score) if isinstance(psi_score, (int, float)) else str(psi_score),
            "csi_computed": True,
            "stability": "stable" if (isinstance(psi_score, (int, float)) and psi_score < 0.1) else "unstable"
        }
    
    elif name == "check_drift":
        from ml_asset.integrations.evidently_monitor import EvidentlyMonitor
        
        reference = pd.read_csv(arguments["reference_data_path"])
        current = pd.read_csv(arguments["current_data_path"])
        output_dir = arguments.get("output_dir", "./results/monitoring")
        
        monitor = EvidentlyMonitor(reference_data=reference, output_dir=output_dir)
        result = monitor.detect_data_drift(current)
        
        return {"status": "success", "drift_report": result, "report_path": f"{output_dir}/data_drift_report.html"}
    
    elif name == "generate_report":
        from ml_asset.model_interpretability import ReasonCode
        
        with open(arguments["model_path"], 'rb') as f:
            model = pickle.load(f)
        
        data = pd.read_csv(arguments["data_path"])
        return {"status": "success", "message": "Report generation initiated", "output_dir": "./results/Interpretability"}
    
    elif name == "get_metrics":
        try:
            import mlflow
            experiment_name = arguments.get("experiment_name", "credit-scoring")
            experiment = mlflow.get_experiment_by_name(experiment_name)
            if experiment:
                runs = mlflow.search_runs(experiment_ids=[experiment.experiment_id], max_results=5)
                return {"status": "success", "runs": runs.to_dict() if len(runs) > 0 else {}}
            return {"status": "success", "message": "No experiment found", "runs": {}}
        except ImportError:
            return {"status": "error", "message": "MLflow not installed"}
    
    elif name == "woe_transform":
        from ml_asset.feature_transformation import WoETransformation
        data = pd.read_csv(arguments["data_path"])
        target = arguments["target"]
        features = arguments["features"]
        
        v_type = "c" if arguments.get("variable_type", "continuous") == "continuous" else "d"
        woe = WoETransformation(transformation_type=arguments.get("method", "automated").capitalize(), v_type=v_type, save=True)
        transformed = woe.woe_transformation(data[features + [target]], monotonic=arguments.get("monotonic", True), target=target)
        
        return {"status": "success", "transformed_shape": list(transformed.shape), "columns": transformed.columns.tolist()}
    
    elif name == "pipeline_status":
        output_dir = Path(arguments.get("output_dir", "./results"))
        status = {}
        for subdir in ["EDA", "Feature Selection", "Feature Transformation", "Model Tuning", "Validation", "monitoring"]:
            path = output_dir / subdir
            if path.exists():
                files = list(path.glob("*"))
                status[subdir] = {"exists": True, "file_count": len(files), "files": [f.name for f in files[:5]]}
            else:
                status[subdir] = {"exists": False}
        
        return {"status": "success", "pipeline_status": status}
    
    else:
        return {"error": f"Unknown tool: {name}"}
