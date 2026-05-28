"""MLflow experiment tracking integration for credit scoring models."""
from __future__ import annotations
import logging
from typing import Any
from pathlib import Path

logger = logging.getLogger(__name__)

class MLFlowTracker:
    """Track ML experiments, parameters, metrics, and artifacts with MLflow."""
    
    def __init__(self, tracking_uri: str = "", experiment_name: str = "credit-scoring"):
        self.tracking_uri = tracking_uri
        self.experiment_name = experiment_name
        self._mlflow = None
        self._run = None
        
    def _ensure_mlflow(self):
        if self._mlflow is None:
            try:
                import mlflow
                self._mlflow = mlflow
                if self.tracking_uri:
                    mlflow.set_tracking_uri(self.tracking_uri)
                mlflow.set_experiment(self.experiment_name)
            except ImportError:
                raise ImportError("mlflow is required. Install with: pip install ml-asset-accelerator[mlops]")
    
    def start_run(self, run_name: str | None = None, tags: dict[str, str] | None = None):
        """Start a new MLflow run."""
        self._ensure_mlflow()
        self._run = self._mlflow.start_run(run_name=run_name, tags=tags)
        logger.info(f"Started MLflow run: {self._run.info.run_id}")
        return self
    
    def end_run(self):
        """End the current MLflow run."""
        if self._mlflow and self._run:
            self._mlflow.end_run()
            logger.info("MLflow run ended.")
            self._run = None
    
    def log_params(self, params: dict[str, Any]):
        """Log hyperparameters."""
        self._ensure_mlflow()
        self._mlflow.log_params(params)
    
    def log_metrics(self, metrics: dict[str, float], step: int | None = None):
        """Log metrics (KS, AUC, Gini, PSI, CSI, etc.)."""
        self._ensure_mlflow()
        self._mlflow.log_metrics(metrics, step=step)
    
    def log_model(self, model, model_name: str = "credit_scoring_model", input_example=None):
        """Log sklearn model to MLflow registry."""
        self._ensure_mlflow()
        self._mlflow.sklearn.log_model(model, model_name, input_example=input_example)
        logger.info(f"Model '{model_name}' logged to MLflow.")
    
    def log_artifact(self, file_path: str | Path, artifact_path: str | None = None):
        """Log an artifact (Excel reports, PMML files, etc.)."""
        self._ensure_mlflow()
        self._mlflow.log_artifact(str(file_path), artifact_path)
    
    def log_grid_search_results(self, results_df, model_list: list, best_index: int = 0):
        """Log grid search results from model_tuning module."""
        self._ensure_mlflow()
        # Log the results table as artifact
        results_path = "/tmp/grid_search_results.csv"
        results_df.to_csv(results_path, index=False)
        self._mlflow.log_artifact(results_path)
        
        # Log best model metrics
        if len(results_df) > 0:
            best_row = results_df.iloc[best_index]
            metrics = {}
            for col in results_df.columns:
                if results_df[col].dtype in ['float64', 'int64']:
                    metrics[f"best_{col}"] = float(best_row[col])
            self.log_metrics(metrics)
    
    def log_validation_metrics(self, ks_train: float, ks_test: float, psi: float, gini_train: float = None, gini_test: float = None):
        """Log model validation metrics."""
        metrics = {"ks_train": ks_train, "ks_test": ks_test, "psi": psi}
        if gini_train is not None:
            metrics["gini_train"] = gini_train
        if gini_test is not None:
            metrics["gini_test"] = gini_test
        self.log_metrics(metrics)
    
    def __enter__(self):
        self.start_run()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.end_run()
        return False
