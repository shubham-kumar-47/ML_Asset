"""Evidently AI integration for data drift and model monitoring."""
from __future__ import annotations
import logging
from typing import Optional
from pathlib import Path
import pandas as pd

logger = logging.getLogger(__name__)

class EvidentlyMonitor:
    """Monitor data drift, model performance, and data quality using Evidently AI."""
    
    def __init__(self, reference_data: pd.DataFrame | None = None, output_dir: str | Path = "./results/monitoring"):
        self.reference_data = reference_data
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._evidently = None
    
    def _ensure_evidently(self):
        if self._evidently is None:
            try:
                import evidently
                self._evidently = evidently
            except ImportError:
                raise ImportError("evidently is required. Install with: pip install ml-asset-accelerator[monitoring]")
    
    def set_reference(self, reference_data: pd.DataFrame):
        """Set reference dataset for drift detection."""
        self.reference_data = reference_data
        logger.info(f"Reference dataset set with shape {reference_data.shape}")
    
    def detect_data_drift(self, current_data: pd.DataFrame, column_mapping=None) -> dict:
        """Detect data drift between reference and current data."""
        self._ensure_evidently()
        from evidently.report import Report
        from evidently.metric_preset import DataDriftPreset
        
        report = Report(metrics=[DataDriftPreset()])
        report.run(reference_data=self.reference_data, current_data=current_data, column_mapping=column_mapping)
        
        # Save HTML report
        report_path = self.output_dir / "data_drift_report.html"
        report.save_html(str(report_path))
        logger.info(f"Data drift report saved to {report_path}")
        
        # Return metrics dict
        result = report.as_dict()
        return result
    
    def classification_performance(self, reference_data: pd.DataFrame, current_data: pd.DataFrame, target: str = "target", prediction: str = "prediction") -> dict:
        """Generate classification performance report."""
        self._ensure_evidently()
        from evidently.report import Report
        from evidently.metric_preset import ClassificationPreset
        from evidently.pipeline.column_mapping import ColumnMapping
        
        column_mapping = ColumnMapping(target=target, prediction=prediction)
        report = Report(metrics=[ClassificationPreset()])
        report.run(reference_data=reference_data, current_data=current_data, column_mapping=column_mapping)
        
        report_path = self.output_dir / "classification_report.html"
        report.save_html(str(report_path))
        logger.info(f"Classification report saved to {report_path}")
        
        return report.as_dict()
    
    def data_quality_check(self, data: pd.DataFrame) -> dict:
        """Run data quality checks."""
        self._ensure_evidently()
        from evidently.report import Report
        from evidently.metric_preset import DataQualityPreset
        
        report = Report(metrics=[DataQualityPreset()])
        report.run(reference_data=self.reference_data, current_data=data)
        
        report_path = self.output_dir / "data_quality_report.html"
        report.save_html(str(report_path))
        logger.info(f"Data quality report saved to {report_path}")
        
        return report.as_dict()
    
    def target_drift(self, current_data: pd.DataFrame, target: str = "target") -> dict:
        """Check for target variable drift (concept drift proxy)."""
        self._ensure_evidently()
        from evidently.report import Report
        from evidently.metric_preset import TargetDriftPreset
        from evidently.pipeline.column_mapping import ColumnMapping
        
        column_mapping = ColumnMapping(target=target)
        report = Report(metrics=[TargetDriftPreset()])
        report.run(reference_data=self.reference_data, current_data=current_data, column_mapping=column_mapping)
        
        report_path = self.output_dir / "target_drift_report.html"
        report.save_html(str(report_path))
        
        return report.as_dict()
    
    def generate_monitoring_dashboard(self, current_data: pd.DataFrame, target: str = "target") -> Path:
        """Generate a comprehensive monitoring dashboard for credit scoring."""
        self._ensure_evidently()
        from evidently.report import Report
        from evidently.metric_preset import DataDriftPreset, DataQualityPreset, TargetDriftPreset
        from evidently.pipeline.column_mapping import ColumnMapping
        
        column_mapping = ColumnMapping(target=target)
        report = Report(metrics=[DataDriftPreset(), DataQualityPreset(), TargetDriftPreset()])
        report.run(reference_data=self.reference_data, current_data=current_data, column_mapping=column_mapping)
        
        dashboard_path = self.output_dir / "monitoring_dashboard.html"
        report.save_html(str(dashboard_path))
        logger.info(f"Monitoring dashboard saved to {dashboard_path}")
        
        return dashboard_path
