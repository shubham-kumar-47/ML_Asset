"""Configuration management for ML Asset Accelerator."""
import os
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class MLAssetConfig:
    """Central configuration for the ML Asset pipeline."""
    output_dir: Path = field(default_factory=lambda: Path(os.environ.get("ML_ASSET_OUTPUT_DIR", "./results")))
    random_state: int = 42
    log_level: str = field(default_factory=lambda: os.environ.get("ML_ASSET_LOG_LEVEL", "INFO"))
    mlflow_tracking_uri: str = field(default_factory=lambda: os.environ.get("MLFLOW_TRACKING_URI", ""))
    mlflow_experiment_name: str = "credit-scoring"
    grafana_endpoint: str = field(default_factory=lambda: os.environ.get("GRAFANA_ENDPOINT", "http://localhost:3000"))
    prometheus_port: int = 8000

    def ensure_directories(self):
        """Create output directories if they don't exist."""
        subdirs = ["EDA", "Feature Selection", "Feature Transformation", "Model Tuning", "Validation", "Y_Variable", "PMML Files", "Interpretability"]
        for sub in subdirs:
            (self.output_dir / sub).mkdir(parents=True, exist_ok=True)
