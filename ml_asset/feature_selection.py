"""Feature Selection module for ML Asset Accelerator.

This module performs feature selection using:
- VARCLUS (unsupervised clustering of features)
- PCA (Principal Component Analysis)
- Information Value (IV)
- VIF (Variance Inflation Factor)
"""
from __future__ import annotations

import logging
import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import scale
from statsmodels.stats.outliers_influence import variance_inflation_factor
from varclushi import VarClusHi

from ml_asset.config import MLAssetConfig
from ml_asset.excel_formatting import ExcelFormatter as ef

logger = logging.getLogger(__name__)
warnings.filterwarnings("ignore")


class FeatureSelection:
    """Feature selection using PCA, VarClus, IV, and VIF.

    Example
    -------
    >>> from ml_asset.feature_selection import FeatureSelection
    >>> fs = FeatureSelection()
    >>> var_list, pc_weights = fs.pca(train, target, threshold=40)
    """

    # Formats - xlsxwriter
    round0 = ef.formatting_xlsxwriter(format_name='round0')
    round2 = ef.formatting_xlsxwriter(format_name='round2')
    round3 = ef.formatting_xlsxwriter(format_name='round3')
    percsign = ef.formatting_xlsxwriter(format_name='percsign')
    cell_highlight1 = ef.formatting_xlsxwriter(format_name='cell_highlight1')
    cell_highlight2 = ef.formatting_xlsxwriter(format_name='cell_highlight2')
    cell_anomaly_bad = ef.formatting_xlsxwriter(format_name='cell_anomaly_bad')
    table_header = ef.formatting_xlsxwriter(format_name='table_header')
    table_title = ef.formatting_xlsxwriter(format_name='table_title')
    cell_even = ef.formatting_xlsxwriter(format_name='cell_even')
    cell_odd = ef.formatting_xlsxwriter(format_name='cell_odd')
    align_centre = ef.formatting_xlsxwriter(format_name='align_centre')
    border1 = ef.formatting_xlsxwriter(format_name='border1')

    def __init__(self, output_dir: Path | None = None) -> None:
        """Initialize FeatureSelection.

        Parameters
        ----------
        output_dir : Path or None
            Output directory. If None, uses config default.
        """
        if output_dir is None:
            config = MLAssetConfig()
            output_dir = config.output_dir / "Feature Selection"
        self._save_directory = output_dir
        self._save_directory.mkdir(parents=True, exist_ok=True)

    @classmethod
    def ensure_directories(cls, output_dir: Path | None = None) -> Path:
        """Create output directories if they don't exist."""
        if output_dir is None:
            config = MLAssetConfig()
            output_dir = config.output_dir / "Feature Selection"
        output_dir.mkdir(parents=True, exist_ok=True)
        return output_dir

    def pca(
        self,
        data: pd.DataFrame,
        target_id: str,
        threshold: float = 40,
    ) -> tuple[list[str], pd.DataFrame]:
        """Perform PCA and select important variables.

        Procedure:
        1. Perform PCA on the given data
        2. Select PCs that explain threshold% variance
        3. From each PC, select the variable with highest absolute loading

        Parameters
        ----------
        data : DataFrame
            Input data with features and target.
        target_id : str
            Target variable column name.
        threshold : float
            Cumulative variance threshold (percentage) for PC selection.

        Returns
        -------
        tuple of (list, DataFrame)
            Selected variable names and PC weights dataframe.
        """
        # Remove target and scale data
        features = data.drop(columns=[target_id], errors='ignore')
        numerics = ['int16', 'int32', 'int64', 'float16', 'float32', 'float64']
        features = features.select_dtypes(include=numerics)
        features = features.dropna(axis=1)

        if len(features.columns) == 0:
            logger.warning("No numeric features available for PCA")
            return [], pd.DataFrame()

        # Scale data
        scaled_data = scale(features)

        # Perform PCA
        n_components = min(len(features.columns), len(features))
        pca = PCA(n_components=n_components)
        pca.fit(scaled_data)

        # Get cumulative explained variance
        cumulative_variance = np.cumsum(pca.explained_variance_ratio_) * 100

        # Select PCs that explain threshold% variance
        n_selected = np.argmax(cumulative_variance >= threshold) + 1
        if cumulative_variance[-1] < threshold:
            n_selected = len(cumulative_variance)

        # Get loadings
        loadings = pd.DataFrame(
            pca.components_[:n_selected].T,
            columns=[f'PC{i+1}' for i in range(n_selected)],
            index=features.columns,
        )

        # Select variable with highest absolute loading from each PC
        selected_vars = []
        for pc_col in loadings.columns:
            max_var = loadings[pc_col].abs().idxmax()
            if max_var not in selected_vars:
                selected_vars.append(max_var)

        # Create weights dataframe
        pc_weights = loadings.copy()
        pc_weights['Max_Loading_PC'] = loadings.abs().idxmax(axis=1)
        pc_weights['Max_Loading_Value'] = loadings.abs().max(axis=1)

        # Save results
        filename = 'PCA_Results'
        filename = ef.create_version(base_filename=filename, path=str(self._save_directory))
        filename += '.xlsx'
        pc_weights.to_excel(str(self._save_directory / filename))
        logger.info("PCA results saved. %d variables selected.", len(selected_vars))

        return selected_vars, pc_weights

    def varclus(
        self,
        data: pd.DataFrame,
        target_id: str,
        max_eigval: float = 1,
        max_cluster: int = 5,
    ) -> pd.DataFrame:
        """Perform Variable Clustering using VarClusHi.

        Parameters
        ----------
        data : DataFrame
            Input data with features and target.
        target_id : str
            Target variable column name.
        max_eigval : float
            Maximum eigenvalue threshold for splitting.
        max_cluster : int
            Maximum number of clusters.

        Returns
        -------
        DataFrame
            Cluster assignments for each variable.
        """
        features = data.drop(columns=[target_id], errors='ignore')
        numerics = ['int16', 'int32', 'int64', 'float16', 'float32', 'float64']
        features = features.select_dtypes(include=numerics)
        features = features.dropna(axis=1)

        if len(features.columns) == 0:
            logger.warning("No numeric features available for VarClus")
            return pd.DataFrame()

        vc = VarClusHi(features, max_eigval2=max_eigval, maxclus=max_cluster)
        vc.varclus()
        result = vc.rsquare

        # Save results
        filename = 'VarClus_Results'
        filename = ef.create_version(base_filename=filename, path=str(self._save_directory))
        filename += '.xlsx'
        result.to_excel(str(self._save_directory / filename), index=False)
        logger.info("VarClus results saved. Found clusters for %d variables.", len(result))

        return result

    def varclus_iv(
        self,
        data: pd.DataFrame,
        target_id: str,
        max_eigval: float = 1,
        max_cluster: int = 40,
    ) -> pd.DataFrame:
        """Perform VarClus combined with Information Value.

        Parameters
        ----------
        data : DataFrame
            Input data with features and target.
        target_id : str
            Target variable name.
        max_eigval : float
            Maximum eigenvalue threshold.
        max_cluster : int
            Maximum number of clusters.

        Returns
        -------
        DataFrame
            Variables with cluster assignments and IV values.
        """
        # First perform VarClus
        varclus_result = self.varclus(data, target_id, max_eigval, max_cluster)

        if varclus_result.empty:
            return pd.DataFrame()

        # Calculate IV for each variable
        features = data.drop(columns=[target_id], errors='ignore')
        numerics = ['int16', 'int32', 'int64', 'float16', 'float32', 'float64']
        features = features.select_dtypes(include=numerics)

        iv_values = {}
        for col in features.columns:
            try:
                iv = self._calculate_iv(data[[col, target_id]], col, target_id)
                iv_values[col] = iv
            except Exception:
                iv_values[col] = 0

        # Merge IV with VarClus results
        iv_df = pd.DataFrame(list(iv_values.items()), columns=['Variable', 'IV'])
        result = varclus_result.merge(iv_df, left_on='Variable', right_on='Variable', how='left')

        return result

    def _calculate_iv(self, data: pd.DataFrame, col: str, target: str, n_bins: int = 10) -> float:
        """Calculate Information Value for a variable."""
        try:
            data_copy = data[[col, target]].dropna()
            data_copy['bin'] = pd.qcut(data_copy[col], q=n_bins, duplicates='drop')

            grouped = data_copy.groupby('bin')[target].agg(['count', 'sum'])
            grouped.columns = ['Total', 'Bads']
            grouped['Goods'] = grouped['Total'] - grouped['Bads']

            total_bads = grouped['Bads'].sum()
            total_goods = grouped['Goods'].sum()

            if total_bads == 0 or total_goods == 0:
                return 0.0

            grouped['Bads%'] = grouped['Bads'] / total_bads
            grouped['Goods%'] = grouped['Goods'] / total_goods
            grouped['WoE'] = np.log((grouped['Goods%'] + 0.0001) / (grouped['Bads%'] + 0.0001))
            grouped['IV'] = (grouped['Goods%'] - grouped['Bads%']) * grouped['WoE']

            return grouped['IV'].sum()
        except Exception:
            return 0.0

    def vif_fun(
        self,
        data: pd.DataFrame,
        target_id: str,
        threshold: float = 10,
    ) -> pd.DataFrame:
        """Calculate VIF and iteratively remove high-VIF variables.

        Parameters
        ----------
        data : DataFrame
            Input data with features and target.
        target_id : str
            Target variable name.
        threshold : float
            VIF threshold for removal (variables with VIF > threshold are removed).

        Returns
        -------
        DataFrame
            VIF values for remaining variables.
        """
        features = data.drop(columns=[target_id], errors='ignore')
        numerics = ['int16', 'int32', 'int64', 'float16', 'float32', 'float64']
        features = features.select_dtypes(include=numerics)
        features = features.dropna(axis=1)

        if len(features.columns) == 0:
            logger.warning("No numeric features available for VIF calculation")
            return pd.DataFrame()

        # Iteratively remove high VIF variables
        selected_cols = list(features.columns)
        vif_overall = pd.DataFrame()

        while True:
            if len(selected_cols) <= 1:
                break

            vif_data = pd.DataFrame()
            vif_data['Feature'] = selected_cols
            try:
                X = features[selected_cols].values.astype(float)
                vif_values = [
                    variance_inflation_factor(X, i) for i in range(X.shape[1])
                ]
                vif_data['VIF'] = vif_values
            except Exception as e:
                logger.warning("VIF calculation error: %s", e)
                break

            max_vif = vif_data['VIF'].max()
            if max_vif <= threshold:
                vif_overall = vif_data
                break
            else:
                # Remove variable with highest VIF
                max_vif_var = vif_data.loc[vif_data['VIF'].idxmax(), 'Feature']
                selected_cols.remove(max_vif_var)
                logger.info("Removed %s (VIF=%.2f)", max_vif_var, max_vif)

        if vif_overall.empty and len(selected_cols) > 0:
            vif_overall = pd.DataFrame({'Feature': selected_cols})

        # Save results
        filename = 'VIF_Results'
        filename = ef.create_version(base_filename=filename, path=str(self._save_directory))
        filename += '.xlsx'

        with pd.ExcelWriter(str(self._save_directory / filename), engine='xlsxwriter') as writer:
            vif_overall.to_excel(writer, sheet_name='VIF', startrow=5, startcol=1, index=False)

        logger.info("VIF analysis complete. %d variables retained.", len(vif_overall))
        return vif_overall
