"""Model Interpretability module for ML Asset Accelerator.

This module provides reason code generation using:
- VWOE (Variable importance induced Weight Of Evidence)
- LIME (Local Interpretable Model-Agnostic Explanation)
- SHAP (SHapley Additive exPlanations)

Also provides separation score and top variable distribution analysis.
"""
from __future__ import annotations

import copy
import logging
import os
import re
import warnings
from pathlib import Path

import lime
import lime.lime_tabular
import numpy as np
import pandas as pd
import shap

from ml_asset.config import MLAssetConfig
from ml_asset.excel_formatting import ExcelFormatter as ef

logger = logging.getLogger(__name__)
warnings.filterwarnings("ignore")


class ReasonCode:
    """Model interpretability using VWOE, LIME, and SHAP.

    Example
    -------
    >>> from ml_asset.model_interpretability import ReasonCode
    >>> rc = ReasonCode()
    >>> reasoning_df = rc.reasons_code(train_data, unique_id, vwoe, binning_flag, topn,
    ...                                 test_data, model_fit, features, model_type,
    ...                                 absent_remove, target_name, algo="shap")
    """

    # Formats - xlsxwriter
    __round0 = ef.formatting_xlsxwriter(format_name='round0')
    __round1 = ef.formatting_xlsxwriter(format_name='round1')
    __round2 = ef.formatting_xlsxwriter(format_name='round2')
    __round3 = ef.formatting_xlsxwriter(format_name='round3')
    __percsign = ef.formatting_xlsxwriter(format_name='percsign')
    __percsignmultipled = ef.formatting_xlsxwriter(format_name='percsignmultipled')
    __cell_highlight1 = ef.formatting_xlsxwriter(format_name='cell_highlight1')
    __cell_highlight2 = ef.formatting_xlsxwriter(format_name='cell_highlight2')
    __cell_highlight3 = ef.formatting_xlsxwriter(format_name='cell_highlight3')
    __cell_highlight4 = ef.formatting_xlsxwriter(format_name='cell_highlight4')
    __cell_highlight5 = ef.formatting_xlsxwriter(format_name='cell_highlight5')
    __cell_highlight6 = ef.formatting_xlsxwriter(format_name='cell_highlight6')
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
        """Initialize ReasonCode.

        Parameters
        ----------
        output_dir : Path or None
            Output directory. If None, uses config default.
        """
        if output_dir is None:
            config = MLAssetConfig()
            output_dir = config.output_dir / "Interpretability"
        self._save_directory = output_dir
        self._save_directory.mkdir(parents=True, exist_ok=True)

    @classmethod
    def ensure_directories(cls, output_dir: Path | None = None) -> Path:
        """Create output directories if they don't exist."""
        if output_dir is None:
            config = MLAssetConfig()
            output_dir = config.output_dir / "Interpretability"
        output_dir.mkdir(parents=True, exist_ok=True)
        return output_dir

    @classmethod
    def reasons_code(
        cls,
        train_data: pd.DataFrame,
        unique_id: str,
        vwoe: pd.DataFrame | None,
        binning_flag: bool,
        topn: int,
        test_data: pd.DataFrame,
        model_fit,
        features: list[str],
        model_type: str,
        absent_remove: bool,
        target_name: str,
        algo: str = "all",
        output_dir: Path | None = None,
    ) -> pd.DataFrame:
        """Generate reason codes using specified algorithm.

        Parameters
        ----------
        train_data : DataFrame
            Training data with X and Y variables.
        unique_id : str
            Name of the unique identifier column.
        vwoe : DataFrame or None
            VWOE dataframe (required for 'vwoe' algo).
        binning_flag : bool
            Whether variables are binned.
        topn : int
            Number of top variables to return.
        test_data : DataFrame
            Test data for predictions.
        model_fit : object
            Trained model object.
        features : list
            List of feature names used in the model.
        model_type : str
            Type of model ('classification' or 'regression').
        absent_remove : bool
            Whether to remove absent features.
        target_name : str
            Name of target variable.
        algo : str
            Algorithm to use: 'vwoe', 'lime', 'shap', or 'all'.
        output_dir : Path or None
            Output directory.

        Returns
        -------
        DataFrame
            Reason codes with top-n variables for each prediction.
        """
        if output_dir is None:
            config = MLAssetConfig()
            output_dir = config.output_dir / "Interpretability"
        output_dir.mkdir(parents=True, exist_ok=True)

        results = pd.DataFrame()

        if algo in ('shap', 'all'):
            shap_result = cls._shap_reasons(
                train_data, test_data, unique_id, model_fit, features, topn, target_name
            )
            if algo == 'shap':
                return shap_result
            results = shap_result

        if algo in ('lime', 'all'):
            lime_result = cls._lime_reasons(
                train_data, test_data, unique_id, model_fit, features, topn, target_name
            )
            if algo == 'lime':
                return lime_result
            if results.empty:
                results = lime_result

        if algo in ('vwoe', 'all'):
            if vwoe is not None:
                vwoe_result = cls._vwoe_reasons(
                    test_data, unique_id, vwoe, features, topn, target_name, binning_flag
                )
                if algo == 'vwoe':
                    return vwoe_result
                if results.empty:
                    results = vwoe_result

        return results

    @classmethod
    def _shap_reasons(
        cls,
        train_data: pd.DataFrame,
        test_data: pd.DataFrame,
        unique_id: str,
        model_fit,
        features: list[str],
        topn: int,
        target_name: str,
    ) -> pd.DataFrame:
        """Generate reason codes using SHAP.

        Returns
        -------
        DataFrame
            SHAP-based reason codes.
        """
        logger.info("Generating SHAP reason codes...")

        try:
            explainer = shap.TreeExplainer(model_fit)
            shap_values = explainer.shap_values(test_data[features])
        except Exception:
            try:
                explainer = shap.KernelExplainer(
                    model_fit.predict_proba, shap.sample(train_data[features], 100)
                )
                shap_values = explainer.shap_values(test_data[features])
            except Exception as e:
                logger.error("SHAP calculation failed: %s", e)
                return pd.DataFrame()

        # Handle binary classification (get values for class 1)
        if isinstance(shap_values, list):
            shap_values = shap_values[1]

        shap_df = pd.DataFrame(shap_values, columns=features, index=test_data.index)

        # Get top-n features for each row
        result_rows = []
        for idx in shap_df.index:
            row_shap = shap_df.loc[idx].abs().sort_values(ascending=False)
            top_vars = row_shap.head(topn)
            row_data = {unique_id: test_data.loc[idx, unique_id] if unique_id in test_data.columns else idx}
            for rank, (var, importance) in enumerate(top_vars.items(), 1):
                row_data[f'Var{rank}'] = var
                row_data[f'Importance{rank}'] = round(importance, 4)
            result_rows.append(row_data)

        result = pd.DataFrame(result_rows)
        logger.info("SHAP reason codes generated for %d observations", len(result))
        return result

    @classmethod
    def _lime_reasons(
        cls,
        train_data: pd.DataFrame,
        test_data: pd.DataFrame,
        unique_id: str,
        model_fit,
        features: list[str],
        topn: int,
        target_name: str,
    ) -> pd.DataFrame:
        """Generate reason codes using LIME.

        Returns
        -------
        DataFrame
            LIME-based reason codes.
        """
        logger.info("Generating LIME reason codes...")

        explainer = lime.lime_tabular.LimeTabularExplainer(
            train_data[features].values,
            feature_names=features,
            mode='classification',
            discretize_continuous=True,
        )

        result_rows = []
        for idx in test_data.index:
            try:
                exp = explainer.explain_instance(
                    test_data.loc[idx, features].values,
                    model_fit.predict_proba,
                    num_features=topn,
                )
                explanation = exp.as_list()

                row_data = {unique_id: test_data.loc[idx, unique_id] if unique_id in test_data.columns else idx}
                for rank, (feature_desc, weight) in enumerate(explanation[:topn], 1):
                    row_data[f'Var{rank}'] = feature_desc
                    row_data[f'Weight{rank}'] = round(weight, 4)
                result_rows.append(row_data)
            except Exception as e:
                logger.warning("LIME failed for index %s: %s", idx, e)

        result = pd.DataFrame(result_rows)
        logger.info("LIME reason codes generated for %d observations", len(result))
        return result

    @classmethod
    def _vwoe_reasons(
        cls,
        test_data: pd.DataFrame,
        unique_id: str,
        vwoe: pd.DataFrame,
        features: list[str],
        topn: int,
        target_name: str,
        binning_flag: bool,
    ) -> pd.DataFrame:
        """Generate reason codes using VWOE.

        Feature rank = WOE * Variable Importance

        Returns
        -------
        DataFrame
            VWOE-based reason codes.
        """
        logger.info("Generating VWOE reason codes...")

        result_rows = []
        for idx in test_data.index:
            row_data = {unique_id: test_data.loc[idx, unique_id] if unique_id in test_data.columns else idx}

            # Map each feature value to its VWOE rank
            feature_ranks = {}
            for feature in features:
                if feature in test_data.columns:
                    value = test_data.loc[idx, feature]
                    # Find matching VWOE entry
                    mask = vwoe['Variable'] == feature
                    if mask.any():
                        feature_vwoe = vwoe[mask]
                        if 'Featur_rank' in feature_vwoe.columns:
                            # Use absolute feature rank
                            feature_ranks[feature] = abs(feature_vwoe['Featur_rank'].iloc[0])
                        elif 'WoE' in feature_vwoe.columns:
                            feature_ranks[feature] = abs(feature_vwoe['WoE'].iloc[0])

            # Sort by rank and get top-n
            sorted_features = sorted(feature_ranks.items(), key=lambda x: x[1], reverse=True)
            for rank, (var, importance) in enumerate(sorted_features[:topn], 1):
                row_data[f'Var{rank}'] = var
                row_data[f'Rank{rank}'] = round(importance, 4)
            result_rows.append(row_data)

        result = pd.DataFrame(result_rows)
        logger.info("VWOE reason codes generated for %d observations", len(result))
        return result

    @classmethod
    def separation_score(
        cls,
        data: pd.DataFrame,
        score_column: str,
        top_vars: list[str],
        n_deciles: int = 10,
    ) -> pd.DataFrame:
        """Calculate separation scores between top and bottom deciles.

        Parameters
        ----------
        data : DataFrame
            Data with scores and features.
        score_column : str
            Column containing model scores/probabilities.
        top_vars : list
            Top variables to analyze.
        n_deciles : int
            Number of deciles.

        Returns
        -------
        DataFrame
            Separation scores for each variable.
        """
        data_sorted = data.sort_values(score_column, ascending=False).reset_index(drop=True)
        decile_size = len(data_sorted) // n_deciles

        top_decile = data_sorted.head(decile_size)
        bottom_decile = data_sorted.tail(decile_size)

        results = []
        for var in top_vars:
            if var in data_sorted.columns:
                top_mean = top_decile[var].mean()
                bottom_mean = bottom_decile[var].mean()
                overall_std = data_sorted[var].std()

                separation = (top_mean - bottom_mean) / overall_std if overall_std > 0 else 0

                results.append({
                    'Variable': var,
                    'Top_Decile_Mean': round(top_mean, 4),
                    'Bottom_Decile_Mean': round(bottom_mean, 4),
                    'Separation_Score': round(separation, 4),
                })

        return pd.DataFrame(results)

    @classmethod
    def vwoe_calculation(
        cls,
        df1: pd.DataFrame,
        y: str,
        feature_imp: pd.DataFrame,
        X_Num: pd.DataFrame | None = None,
        binning: bool = False,
    ) -> pd.DataFrame:
        """Calculate VWOE (Variable importance weighted WoE).

        Parameters
        ----------
        df1 : DataFrame
            Data with features and target.
        y : str
            Target variable name.
        feature_imp : DataFrame
            Feature importance dataframe with 'feature' and 'importance' columns.
        X_Num : DataFrame or None
            Numeric features (for detecting numeric types).
        binning : bool
            Whether features are already binned.

        Returns
        -------
        DataFrame
            VWOE dataframe with Variable, Value, Featur_rank, Lower, Upper, Type.
        """
        if X_Num is None:
            numerics = ['int16', 'int32', 'int64', 'float16', 'float32', 'float64']
            X_Num = df1.select_dtypes(include=numerics)

        def calc_woe(df: pd.DataFrame, feature: str, target: str) -> pd.DataFrame:
            """Calculate WoE for a single feature."""
            lst = []
            if feature in X_Num.columns and not binning:
                df[feature] = pd.qcut(df[feature], q=10, duplicates='drop')

            df_grouped = df.groupby(feature)[target].agg(['count', 'sum']).reset_index()
            df_grouped.columns = ['Value', 'All', 'Bad']
            df_grouped['Good'] = df_grouped['All'] - df_grouped['Bad']

            total_bad = df_grouped['Bad'].sum()
            total_good = df_grouped['Good'].sum()

            df_grouped['Share'] = df_grouped['All'] / df_grouped['All'].sum()
            df_grouped['Bad Rate'] = df_grouped['Bad'] / df_grouped['All']

            if total_good > 0:
                df_grouped['Distribution Good'] = df_grouped['Good'] / total_good
            else:
                df_grouped['Distribution Good'] = 0

            if total_bad > 0:
                df_grouped['Distribution Bad'] = df_grouped['Bad'] / total_bad
            else:
                df_grouped['Distribution Bad'] = 0

            df_grouped['WoE'] = np.log(
                (df_grouped['Distribution Good'] + 0.0001) / (df_grouped['Distribution Bad'] + 0.0001)
            )

            data = df_grouped.copy()
            data['Variable'] = feature
            data.index = range(len(data.index))

            if feature in X_Num.columns and not binning:
                data['Lower'] = data['Value'].apply(lambda x: x.left if hasattr(x, 'left') else '-')
                data['Upper'] = data['Value'].apply(lambda x: x.right if hasattr(x, 'right') else '-')
                data['Type'] = 'Numeric'
            else:
                data['Lower'] = '-'
                data['Upper'] = '-'
                data['Type'] = 'character'
            return data

        d = pd.DataFrame(
            columns=['Variable', 'Value', 'All', 'Good', 'Bad', 'Share', 'Bad Rate',
                     'Distribution Good', 'Distribution Bad', 'WoE', 'Lower', 'Upper', 'Type']
        )

        for i in df1.columns:
            if i != y:
                data = calc_woe(df1.copy(), i, y)
                d = pd.concat([d, data], sort=False)

        # Getting feature importance
        woe_file = d[['Variable', 'Value', 'WoE', 'Lower', 'Upper', 'Type']]
        feature_imp = feature_imp[['feature', 'importance']]

        V_WOE = woe_file.merge(feature_imp, left_on='Variable', right_on='feature', how='left')
        V_WOE['Featur_rank'] = V_WOE['WoE'] * V_WOE['importance']

        final_VWOE = V_WOE[['Variable', 'Value', 'Featur_rank', 'Lower', 'Upper', 'Type']]

        return final_VWOE
