"""Grafana dashboard and Prometheus metrics integration."""
from __future__ import annotations
import logging
import json
from typing import Any
from pathlib import Path

logger = logging.getLogger(__name__)

class MetricsExporter:
    """Export ML metrics to Prometheus format for Grafana visualization."""
    
    def __init__(self, port: int = 8000):
        self.port = port
        self._metrics = {}
        self._prom = None
    
    def _ensure_prometheus(self):
        if self._prom is None:
            try:
                import prometheus_client
                self._prom = prometheus_client
            except ImportError:
                raise ImportError("prometheus-client required. Install with: pip install ml-asset-accelerator[monitoring]")
    
    def register_model_metrics(self):
        """Register standard credit scoring metrics."""
        self._ensure_prometheus()
        self._metrics['ks_statistic'] = self._prom.Gauge('model_ks_statistic', 'KS Statistic', ['dataset'])
        self._metrics['auc_roc'] = self._prom.Gauge('model_auc_roc', 'Area Under ROC Curve', ['dataset'])
        self._metrics['gini'] = self._prom.Gauge('model_gini_coefficient', 'Gini Coefficient', ['dataset'])
        self._metrics['psi'] = self._prom.Gauge('model_psi', 'Population Stability Index')
        self._metrics['csi'] = self._prom.Gauge('model_csi', 'Characteristic Stability Index', ['feature'])
        self._metrics['drift_score'] = self._prom.Gauge('data_drift_score', 'Data Drift Score', ['feature'])
        self._metrics['prediction_count'] = self._prom.Counter('model_predictions_total', 'Total predictions made')
        self._metrics['bad_rate'] = self._prom.Gauge('model_bad_rate', 'Current Bad Rate', ['decile'])
        logger.info("Prometheus metrics registered.")
    
    def update_metrics(self, ks_train: float = None, ks_test: float = None, auc_train: float = None, auc_test: float = None, psi: float = None, csi_values: dict = None):
        """Update metric values."""
        if ks_train is not None:
            self._metrics['ks_statistic'].labels(dataset='train').set(ks_train)
        if ks_test is not None:
            self._metrics['ks_statistic'].labels(dataset='test').set(ks_test)
        if auc_train is not None:
            self._metrics['auc_roc'].labels(dataset='train').set(auc_train)
        if auc_test is not None:
            self._metrics['auc_roc'].labels(dataset='test').set(auc_test)
        if psi is not None:
            self._metrics['psi'].set(psi)
        if csi_values:
            for feature, value in csi_values.items():
                self._metrics['csi'].labels(feature=feature).set(value)
    
    def start_server(self):
        """Start Prometheus metrics HTTP server."""
        self._ensure_prometheus()
        self._prom.start_http_server(self.port)
        logger.info(f"Prometheus metrics server started on port {self.port}")


class GrafanaDashboardManager:
    """Manage Grafana dashboards for credit scoring monitoring."""
    
    def __init__(self, output_dir: str | Path = "./monitoring/grafana/dashboards"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
    
    def generate_credit_scoring_dashboard(self) -> Path:
        """Generate a pre-built Grafana dashboard JSON for credit scoring KPIs."""
        dashboard = {
            "annotations": {"list": []},
            "editable": True,
            "fiscalYearStartMonth": 0,
            "graphTooltip": 0,
            "id": None,
            "links": [],
            "panels": [
                {
                    "title": "KS Statistic (Train vs Test)",
                    "type": "timeseries",
                    "gridPos": {"h": 8, "w": 12, "x": 0, "y": 0},
                    "targets": [
                        {"expr": "model_ks_statistic{dataset=\"train\"}", "legendFormat": "Train KS"},
                        {"expr": "model_ks_statistic{dataset=\"test\"}", "legendFormat": "Test KS"}
                    ]
                },
                {
                    "title": "AUC-ROC",
                    "type": "timeseries",
                    "gridPos": {"h": 8, "w": 12, "x": 12, "y": 0},
                    "targets": [
                        {"expr": "model_auc_roc{dataset=\"train\"}", "legendFormat": "Train AUC"},
                        {"expr": "model_auc_roc{dataset=\"test\"}", "legendFormat": "Test AUC"}
                    ]
                },
                {
                    "title": "Population Stability Index (PSI)",
                    "type": "gauge",
                    "gridPos": {"h": 8, "w": 8, "x": 0, "y": 8},
                    "targets": [{"expr": "model_psi", "legendFormat": "PSI"}],
                    "fieldConfig": {
                        "defaults": {
                            "thresholds": {
                                "steps": [
                                    {"color": "green", "value": 0},
                                    {"color": "yellow", "value": 0.1},
                                    {"color": "red", "value": 0.25}
                                ]
                            }
                        }
                    }
                },
                {
                    "title": "Characteristic Stability Index (CSI)",
                    "type": "barchart",
                    "gridPos": {"h": 8, "w": 8, "x": 8, "y": 8},
                    "targets": [{"expr": "model_csi", "legendFormat": "{{feature}}"}]
                },
                {
                    "title": "Data Drift Score by Feature",
                    "type": "heatmap",
                    "gridPos": {"h": 8, "w": 8, "x": 16, "y": 8},
                    "targets": [{"expr": "data_drift_score", "legendFormat": "{{feature}}"}]
                },
                {
                    "title": "Bad Rate by Decile",
                    "type": "barchart",
                    "gridPos": {"h": 8, "w": 12, "x": 0, "y": 16},
                    "targets": [{"expr": "model_bad_rate", "legendFormat": "{{decile}}"}]
                },
                {
                    "title": "Total Predictions",
                    "type": "stat",
                    "gridPos": {"h": 8, "w": 12, "x": 12, "y": 16},
                    "targets": [{"expr": "model_predictions_total", "legendFormat": "Predictions"}]
                }
            ],
            "schemaVersion": 38,
            "tags": ["credit-scoring", "ml-monitoring"],
            "templating": {"list": []},
            "time": {"from": "now-24h", "to": "now"},
            "title": "Credit Scoring Model Monitoring",
            "uid": "credit-scoring-dashboard"
        }
        
        dashboard_path = self.output_dir / "credit_scoring.json"
        with open(dashboard_path, 'w') as f:
            json.dump({"dashboard": dashboard, "overwrite": True}, f, indent=2)
        
        logger.info(f"Grafana dashboard saved to {dashboard_path}")
        return dashboard_path
