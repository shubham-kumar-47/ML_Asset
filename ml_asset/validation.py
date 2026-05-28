"""Model Validation module for ML Asset Accelerator.

This module contains functions for:
- KS (Kolmogorov-Smirnov) statistic
- PSI (Population Stability Index)
- CSI (Characteristic Stability Index)
- Concordance/Discordance
"""
from __future__ import annotations

import logging
import os
import warnings
from pathlib import Path

import numpy as np
import packaging.version
import pandas as pd

from ml_asset.config import MLAssetConfig
from ml_asset.excel_formatting import ExcelFormatter as ef

logger = logging.getLogger(__name__)
warnings.filterwarnings("ignore")


class Validation:
    """Model Validation class for KS, PSI, CSI, and concordance calculations.

    Example
    -------
    >>> from ml_asset.validation import Validation
    >>> val = Validation()
    >>> ks_result = val.calculate_ks(y_train, train_proba, y_test, test_proba)
    """

    # Formats
    __round0 = ef.formatting_xlsxwriter(format_name='round0')
    __round2 = ef.formatting_xlsxwriter(format_name='round2')
    __round3 = ef.formatting_xlsxwriter(format_name='round3')
    __percsign = ef.formatting_xlsxwriter(format_name='percsign')
    __percsignmultipled = ef.formatting_xlsxwriter(format_name='percsignmultipled')
    __cell_highlight1 = ef.formatting_xlsxwriter(format_name='cell_highlight1')
    __cell_highlight2 = ef.formatting_xlsxwriter(format_name='cell_highlight2')
    __cell_highlight3 = ef.formatting_xlsxwriter(format_name='cell_highlight3')
    __cell_anomaly_bad = ef.formatting_xlsxwriter(format_name='cell_anomaly_bad')
    __cell_anomaly_good = ef.formatting_xlsxwriter(format_name='cell_anomaly_good')
    __table_header = ef.formatting_xlsxwriter(format_name='table_header')
    __table_title = ef.formatting_xlsxwriter(format_name='table_title')
    __cell_even = ef.formatting_xlsxwriter(format_name='cell_even')
    __cell_odd = ef.formatting_xlsxwriter(format_name='cell_odd')
    __align_centre = ef.formatting_xlsxwriter(format_name='align_centre')
    __border1 = ef.formatting_xlsxwriter(format_name='border1')
    __border2 = ef.formatting_xlsxwriter(format_name='border2')

    def __init__(self, output_dir: Path | None = None) -> None:
        """Initialize Validation.

        Parameters
        ----------
        output_dir : Path or None
            Output directory. If None, uses config default.
        """
        if output_dir is None:
            config = MLAssetConfig()
            output_dir = config.output_dir / "Validation"
        self._save_directory = output_dir
        self._save_directory.mkdir(parents=True, exist_ok=True)

    @classmethod
    def ensure_directories(cls, output_dir: Path | None = None) -> Path:
        """Create output directories if they don't exist."""
        if output_dir is None:
            config = MLAssetConfig()
            output_dir = config.output_dir / "Validation"
        output_dir.mkdir(parents=True, exist_ok=True)
        return output_dir

    def calculate_ks(
        self,
        y_train: pd.Series | np.ndarray,
        train_proba: np.ndarray,
        y_test: pd.Series | np.ndarray,
        test_proba: np.ndarray,
        n_deciles: int = 10,
    ) -> pd.DataFrame:
        """Calculate KS statistic for train and test datasets.

        The KS statistic measures the model's ability to separate good and bad accounts.

        Parameters
        ----------
        y_train : array-like
            Training actual values.
        train_proba : array-like
            Training predicted probabilities.
        y_test : array-like
            Test actual values.
        test_proba : array-like
            Test predicted probabilities.
        n_deciles : int
            Number of deciles for calculation.

        Returns
        -------
        DataFrame
            KS analysis results with decile-level metrics.
        """
        train_ks_table = self._ks_table(y_train, train_proba, n_deciles, prefix='train')
        test_ks_table = self._ks_table(y_test, test_proba, n_deciles, prefix='test')

        # Combine
        result = pd.merge(
            train_ks_table, test_ks_table,
            on='Decile', how='outer', suffixes=('_train', '_test')
        )

        train_max_ks = train_ks_table['KS'].max()
        test_max_ks = test_ks_table['KS'].max()
        logger.info("KS - Train: %.4f, Test: %.4f", train_max_ks, test_max_ks)

        return result

    def _ks_table(
        self,
        y_actual: pd.Series | np.ndarray,
        y_proba: np.ndarray,
        n_deciles: int = 10,
        prefix: str = '',
    ) -> pd.DataFrame:
        """Build KS table for a single dataset."""
        df = pd.DataFrame({'actual': np.array(y_actual), 'proba': np.array(y_proba)})
        df = df.sort_values('proba', ascending=False).reset_index(drop=True)

        # Assign deciles
        df['Decile'] = pd.qcut(df.index, q=n_deciles, labels=False, duplicates='drop') + 1

        # Aggregate by decile
        grouped = df.groupby('Decile').agg(
            Total=('actual', 'count'),
            Events=('actual', 'sum'),
            Avg_Score=('proba', 'mean'),
            Min_Score=('proba', 'min'),
            Max_Score=('proba', 'max'),
        ).reset_index()

        grouped['Non_Events'] = grouped['Total'] - grouped['Events']

        total_events = grouped['Events'].sum()
        total_non_events = grouped['Non_Events'].sum()

        if total_events > 0:
            grouped['Cum_Events%'] = grouped['Events'].cumsum() / total_events * 100
        else:
            grouped['Cum_Events%'] = 0

        if total_non_events > 0:
            grouped['Cum_Non_Events%'] = grouped['Non_Events'].cumsum() / total_non_events * 100
        else:
            grouped['Cum_Non_Events%'] = 0

        grouped['KS'] = abs(grouped['Cum_Events%'] - grouped['Cum_Non_Events%'])
        grouped['Event_Rate'] = grouped['Events'] / grouped['Total'] * 100
        grouped['Capture%'] = grouped['Events'].cumsum() / total_events * 100 if total_events > 0 else 0
        grouped['Lift'] = grouped['Event_Rate'] / (total_events / len(df) * 100)

        return grouped

    def calculate_psi(
        self,
        expected: np.ndarray | pd.Series,
        actual: np.ndarray | pd.Series,
        n_bins: int = 10,
    ) -> float:
        """Calculate Population Stability Index.

        PSI quantifies shifts in population dynamics over time.
        - PSI < 0.10: minimal shift
        - 0.10 <= PSI < 0.25: minor shift
        - PSI >= 0.25: significant shift

        Parameters
        ----------
        expected : array-like
            Development/training sample scores.
        actual : array-like
            Recent/test sample scores.
        n_bins : int
            Number of bins for calculation.

        Returns
        -------
        float
            PSI value.
        """
        expected = np.array(expected)
        actual = np.array(actual)

        # Create bins based on expected distribution
        breakpoints = np.percentile(expected, np.linspace(0, 100, n_bins + 1))
        breakpoints[0] = -np.inf
        breakpoints[-1] = np.inf
        breakpoints = np.unique(breakpoints)

        expected_counts = np.histogram(expected, bins=breakpoints)[0]
        actual_counts = np.histogram(actual, bins=breakpoints)[0]

        # Convert to proportions
        expected_pct = expected_counts / len(expected)
        actual_pct = actual_counts / len(actual)

        # Avoid division by zero
        expected_pct = np.clip(expected_pct, 0.0001, None)
        actual_pct = np.clip(actual_pct, 0.0001, None)

        # Calculate PSI
        psi = np.sum((actual_pct - expected_pct) * np.log(actual_pct / expected_pct))

        logger.info("PSI: %.4f", psi)
        return float(psi)

    def calculate_csi(
        self,
        dev_data: pd.DataFrame,
        recent_data: pd.DataFrame,
        variables: list[str] | None = None,
        n_bins: int = 10,
    ) -> pd.DataFrame:
        """Calculate Characteristic Stability Index for variables.

        CSI measures the change in distribution of individual variables
        between development and recent data.

        Parameters
        ----------
        dev_data : DataFrame
            Development/training data.
        recent_data : DataFrame
            Recent/Validation data.
        variables : list or None
            Variables to analyze. If None, uses all numeric columns.
        n_bins : int
            Number of bins.

        Returns
        -------
        DataFrame
            CSI values for each variable.
        """
        if variables is None:
            numerics = ['int16', 'int32', 'int64', 'float16', 'float32', 'float64']
            variables = dev_data.select_dtypes(include=numerics).columns.tolist()

        results = []
        for var in variables:
            if var in dev_data.columns and var in recent_data.columns:
                try:
                    dev_vals = dev_data[var].dropna().values
                    recent_vals = recent_data[var].dropna().values

                    if len(dev_vals) == 0 or len(recent_vals) == 0:
                        continue

                    csi = self._calculate_variable_csi(dev_vals, recent_vals, n_bins)
                    results.append({'Variable': var, 'CSI': csi})
                except Exception as e:
                    logger.warning("CSI calculation failed for %s: %s", var, e)

        result_df = pd.DataFrame(results)
        if not result_df.empty:
            result_df = result_df.sort_values('CSI', ascending=False).reset_index(drop=True)

        logger.info("CSI calculated for %d variables", len(result_df))
        return result_df

    def _calculate_variable_csi(
        self,
        dev_vals: np.ndarray,
        recent_vals: np.ndarray,
        n_bins: int,
    ) -> float:
        """Calculate CSI for a single variable."""
        breakpoints = np.percentile(dev_vals, np.linspace(0, 100, n_bins + 1))
        breakpoints[0] = -np.inf
        breakpoints[-1] = np.inf
        breakpoints = np.unique(breakpoints)

        dev_counts = np.histogram(dev_vals, bins=breakpoints)[0]
        recent_counts = np.histogram(recent_vals, bins=breakpoints)[0]

        dev_pct = dev_counts / len(dev_vals)
        recent_pct = recent_counts / len(recent_vals)

        dev_pct = np.clip(dev_pct, 0.0001, None)
        recent_pct = np.clip(recent_pct, 0.0001, None)

        csi = np.sum((recent_pct - dev_pct) * np.log(recent_pct / dev_pct))
        return float(csi)

    def concordance_discordance(
        self,
        y_actual: pd.Series | np.ndarray,
        y_predicted_proba: np.ndarray,
        sample_size: int | None = None,
    ) -> dict[str, float]:
        """Calculate concordant, discordant, and tied percentages.

        Parameters
        ----------
        y_actual : array-like
            Actual target values.
        y_predicted_proba : array-like
            Predicted probabilities.
        sample_size : int or None
            Sample size for calculation (for large datasets).

        Returns
        -------
        dict
            Dictionary with concordant%, discordant%, tied%, and pairs count.
        """
        y_actual = np.array(y_actual)
        y_predicted_proba = np.array(y_predicted_proba)

        events_idx = np.where(y_actual == 1)[0]
        non_events_idx = np.where(y_actual == 0)[0]

        # Sample if dataset is large
        if sample_size is not None:
            if len(events_idx) > sample_size:
                events_idx = np.random.choice(events_idx, sample_size, replace=False)
            if len(non_events_idx) > sample_size:
                non_events_idx = np.random.choice(non_events_idx, sample_size, replace=False)

        concordant = 0
        discordant = 0
        tied = 0
        total_pairs = len(events_idx) * len(non_events_idx)

        if total_pairs == 0:
            return {
                'concordant%': 0.0,
                'discordant%': 0.0,
                'tied%': 0.0,
                'total_pairs': 0,
            }

        for event_i in events_idx:
            event_proba = y_predicted_proba[event_i]
            concordant += np.sum(y_predicted_proba[non_events_idx] < event_proba)
            discordant += np.sum(y_predicted_proba[non_events_idx] > event_proba)
            tied += np.sum(y_predicted_proba[non_events_idx] == event_proba)

        result = {
            'concordant%': round(concordant / total_pairs * 100, 2),
            'discordant%': round(discordant / total_pairs * 100, 2),
            'tied%': round(tied / total_pairs * 100, 2),
            'total_pairs': total_pairs,
        }

        logger.info(
            "Concordance: %.2f%%, Discordance: %.2f%%, Tied: %.2f%%",
            result['concordant%'], result['discordant%'], result['tied%'],
        )
        return result
