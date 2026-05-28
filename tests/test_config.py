"""Tests for the config module."""
import os
from pathlib import Path

import pytest

from ml_asset.config import MLAssetConfig


class TestDefaultConfig:
    """Test default configuration values."""

    def test_default_config(self):
        """Verify defaults are set correctly."""
        config = MLAssetConfig()

        assert config.random_state == 42
        assert config.log_level == "INFO"
        assert config.mlflow_experiment_name == "credit-scoring"
        assert config.prometheus_port == 8000
        assert isinstance(config.output_dir, Path)

    def test_config_from_env(self, monkeypatch):
        """Verify env var override works."""
        monkeypatch.setenv("ML_ASSET_OUTPUT_DIR", "/tmp/test_output")
        monkeypatch.setenv("ML_ASSET_LOG_LEVEL", "DEBUG")

        config = MLAssetConfig()

        assert str(config.output_dir) == "/tmp/test_output"
        assert config.log_level == "DEBUG"

    def test_ensure_directories(self, tmp_path):
        """Verify dirs are created in tmp_path."""
        output_dir = tmp_path / "test_results"
        config = MLAssetConfig(output_dir=output_dir)
        config.ensure_directories()

        # Verify subdirectories were created
        expected_subdirs = [
            "EDA", "Feature Selection", "Feature Transformation",
            "Model Tuning", "Validation", "Y_Variable", "PMML Files",
            "Interpretability",
        ]
        for subdir in expected_subdirs:
            assert (output_dir / subdir).exists()
            assert (output_dir / subdir).is_dir()
