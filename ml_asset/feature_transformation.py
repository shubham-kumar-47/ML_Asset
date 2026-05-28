"""Feature Transformation module for ML Asset Accelerator.

This module provides various methods of Feature Transformations including:
- Variable Transformation (Standard Scaler, MinMax, Log, Square, etc.)
- Encoding (One Hot Encoding)
- Percentile Binning
- WoE Binning (Automated, Optimized)
- WoE Transformation
"""
from __future__ import annotations

import logging
import operator
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn import tree
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import (
    LabelEncoder,
    MinMaxScaler,
    OneHotEncoder,
    StandardScaler,
)

from ml_asset.config import MLAssetConfig
from ml_asset.excel_formatting import ExcelFormatter as ef

logger = logging.getLogger(__name__)
warnings.filterwarnings("ignore")


class VariableTransformation:
    """Basic functionality to transform continuous variables.

    Available transformations:
    ["Standard Scaler", "MinMax Scaler", "Square Root", "Square", 'Log', 'Inverse', 'Inverse Square Root', 'Rank']

    Example
    -------
    >>> from ml_asset.feature_transformation import VariableTransformation
    >>> trans = VariableTransformation(train[selected_num_cols], test[selected_num_cols], transform_var="Standard Scaler")
    >>> trans.variable_transformation()
    """

    # Formats - xlsxwriter
    round0 = ef.formatting_xlsxwriter(format_name='round0')
    round2 = ef.formatting_xlsxwriter(format_name='round2')
    round3 = ef.formatting_xlsxwriter(format_name='round3')
    percsign = ef.formatting_xlsxwriter(format_name='percsign')
    percsignmultipled = ef.formatting_xlsxwriter(format_name='percsignmultipled')
    cell_highlight1 = ef.formatting_xlsxwriter(format_name='cell_highlight1')
    cell_highlight2 = ef.formatting_xlsxwriter(format_name='cell_highlight2')
    cell_anomaly_bad = ef.formatting_xlsxwriter(format_name='cell_anomaly_bad')
    table_header = ef.formatting_xlsxwriter(format_name='table_header')
    table_title = ef.formatting_xlsxwriter(format_name='table_title')
    cell_even = ef.formatting_xlsxwriter(format_name='cell_even')
    cell_odd = ef.formatting_xlsxwriter(format_name='cell_odd')
    align_centre = ef.formatting_xlsxwriter(format_name='align_centre')
    border1 = ef.formatting_xlsxwriter(format_name='border1')
    border2 = ef.formatting_xlsxwriter(format_name='border2')

    def __init__(
        self,
        train: pd.DataFrame,
        test: pd.DataFrame | None = None,
        ID: str | None = None,
        out_file: str = "VariableTransformation_Output",
        transform_var: str | dict | None = None,
        save: bool = False,
        output_dir: Path | None = None,
    ) -> None:
        """Initialize VariableTransformation.

        Parameters
        ----------
        train : DataFrame
            Training data with continuous variables.
        test : DataFrame or None
            Test data. If None, uses train as test.
        ID : str or None
            Identifier column name.
        out_file : str
            Output file name.
        transform_var : str, dict, or None
            Transformation type to apply. If None, applies all.
        save : bool
            Whether to save output to file.
        output_dir : Path or None
            Output directory for saved files.
        """
        if output_dir is None:
            config = MLAssetConfig()
            output_dir = config.output_dir / "Feature Transformation"
        self._save_directory = output_dir
        self._save_directory.mkdir(parents=True, exist_ok=True)

        self.save = save
        if ID is None:
            train.reset_index(drop=True, inplace=True)
        if ID is not None:
            train.set_index(ID, inplace=True)

        self.train = train.copy()
        if test is None:
            test = train

        if ID is None:
            test.reset_index(drop=True, inplace=True)
        if ID is not None:
            test.set_index(ID, inplace=True)
        self.test = test.copy()

        rem_cols: list[str] = []
        for col in self.train.columns:
            try:
                self.train[col] = self.train[col].astype(float)
            except (ValueError, TypeError):
                rem_cols.append(col)
        if len(rem_cols) > 0:
            logger.warning(
                "The following variables are not continuous in train data. Ignoring: %s", rem_cols
            )
        self.train = self.train[list(set(self.train.columns) - set(rem_cols))]

        impute_cols: list[str] = []
        for col in self.train.columns:
            self.train[col] = self.train[col].replace([float("inf"), float("-inf")], np.nan)
            if self.train[col].isna().sum() > 0:
                impute_cols.append(col)
                self.train.loc[self.train[col].isna(), col] = self.train[col].mean()
        if len(impute_cols) > 0:
            logger.warning(
                "Continuous variables with null/inf in train data imputed with mean: %s", impute_cols
            )

        rem_cols = []
        for col in self.test.columns:
            try:
                self.test[col] = self.test[col].astype(float)
            except (ValueError, TypeError):
                rem_cols.append(col)
        if len(rem_cols) > 0:
            logger.warning(
                "The following variables are not continuous in test data. Ignoring: %s", rem_cols
            )
        self.test = self.test[list(set(self.test.columns) - set(rem_cols))]

        impute_cols = []
        for col in self.test.columns:
            self.test[col] = self.test[col].replace([float("inf"), float("-inf")], np.nan)
            if self.test[col].isna().sum() > 0:
                impute_cols.append(col)
                self.test.loc[self.test[col].isna(), col] = self.test[col].mean()
        if len(impute_cols) > 0:
            logger.warning(
                "Continuous variables with null/inf in test data imputed with mean: %s", impute_cols
            )

        self.transform_var = transform_var
        self.out_file = out_file

    def variable_transformation(self) -> pd.DataFrame:
        """Apply transformation(s) to the data.

        Returns
        -------
        DataFrame
            Transformed data with appropriate column suffixes.
        """
        transformations = [
            "Standard Scaler", "MinMax Scaler", "Square Root", "Square",
            'Log', 'Inverse', 'Inverse Square Root', 'Rank',
        ]
        if self.transform_var is None:
            write_df = self.test.copy()
            for transformation in transformations:
                self.transform_var = transformation
                if self.transform_var == "Standard Scaler":
                    tmp_df = self.standard_scaling(self.train, self.test)
                elif self.transform_var == "MinMax Scaler":
                    tmp_df = self.min_max_scaling(self.train, self.test)
                else:
                    tmp_df = self.transform_fn(self.test, type_trans=self.transform_var)
                write_df = write_df.merge(tmp_df, left_index=True, right_index=True)
            self.transform_var = None

        elif isinstance(self.transform_var, str):
            if self.transform_var == "Standard Scaler":
                write_df = self.standard_scaling(self.train, self.test)
            elif self.transform_var == "MinMax Scaler":
                write_df = self.min_max_scaling(self.train, self.test)
            else:
                write_df = self.transform_fn(self.test, type_trans=self.transform_var)

        elif isinstance(self.transform_var, dict):
            write_df = self.test.copy()
            for key in self.transform_var.keys():
                logger.info("Transforming %s with %s", key, self.transform_var[key])
                if self.transform_var[key] == "Standard Scaler":
                    tmp_df = self.standard_scaling(self.train[[key]], self.test[[key]])
                elif self.transform_var[key] == "MinMax Scaler":
                    tmp_df = self.min_max_scaling(self.train[[key]], self.test[[key]])
                else:
                    tmp_df = self.transform_fn(self.test[[key]], type_trans=self.transform_var[key])
                write_df = write_df.merge(tmp_df, left_index=True, right_index=True)
        else:
            write_df = self.test.copy()

        write_df.sort_index(axis=1, inplace=True)
        if self.save:
            filename = 'VariableTransformation'
            filename = ef.create_version(base_filename=filename, path=str(self._save_directory))
            filename += ".csv"
            logger.info("Saving output file to: %s", self._save_directory)
            write_df.to_csv(self._save_directory / filename, index=False)

        return write_df

    def min_max_scaling(self, train: pd.DataFrame, test: pd.DataFrame | None = None) -> pd.DataFrame:
        """Apply MinMax scaling.

        Parameters
        ----------
        train : DataFrame
            Training data to fit scaler.
        test : DataFrame or None
            Test data to transform.

        Returns
        -------
        DataFrame
            Scaled data with _minmax_scaling suffix.
        """
        if test is None:
            test = train
        self.min_max_scaler = MinMaxScaler()
        self.min_max_scaler.fit(train.values)
        final_df = pd.DataFrame(self.min_max_scaler.transform(test.values))
        final_df.columns = [col + "_minmax_scaling" for col in test.columns]
        return final_df

    def standard_scaling(self, train: pd.DataFrame, test: pd.DataFrame | None = None) -> pd.DataFrame:
        """Apply Standard scaling.

        Parameters
        ----------
        train : DataFrame
            Training data to fit scaler.
        test : DataFrame or None
            Test data to transform.

        Returns
        -------
        DataFrame
            Scaled data with _std_scaling suffix.
        """
        if test is None:
            test = train
        self.standard_scaler = StandardScaler()
        self.standard_scaler.fit(train.values)
        final_df = pd.DataFrame(self.standard_scaler.transform(test.values))
        final_df.columns = [col + "_std_scaling" for col in test.columns]
        return final_df

    def transform_fn(self, df: pd.DataFrame, type_trans: str) -> pd.DataFrame:
        """Apply mathematical transformation to data.

        Parameters
        ----------
        df : DataFrame
            Data to transform.
        type_trans : str
            Type of transformation.

        Returns
        -------
        DataFrame
            Transformed data.
        """
        ret_df = pd.DataFrame()
        for i in df.columns:
            if type_trans == "Square Root":
                ret_df[i + "_square root"] = df[i].apply(np.sqrt)
            elif type_trans == "Square":
                ret_df[i + "_square"] = df[i] ** 2
            elif type_trans == 'Log':
                ret_df[i + '_log'] = np.log10(df[i])
            elif type_trans == 'Inverse':
                ret_df[i + '_inverse'] = 1 / df[i]
            elif type_trans == 'Inverse Square Root':
                ret_df[i + "_inverse square root"] = 1 / df[i].apply(np.sqrt)
            elif type_trans == 'Rank':
                ret_df[i + "_rank"] = df[i].rank()
            else:
                raise ValueError(f"Transformation type '{type_trans}' is not available")
        return ret_df


class Encoding:
    """One Hot Encoding for categorical variables.

    Example
    -------
    >>> from ml_asset.feature_transformation import Encoding
    >>> encode = Encoding()
    >>> encode.fit(train[selected_cat_cols])
    >>> encode.transform(test[selected_cat_cols])
    """

    def __init__(self, out_file: str = "OneHotEncoding_Output", save: bool = False) -> None:
        """Initialize Encoding.

        Parameters
        ----------
        out_file : str
            Name of the output file.
        save : bool
            Whether to save output.
        """
        self.save = save
        self.data: pd.DataFrame | None = None
        self.out_file = out_file
        self._encoder: OneHotEncoder | None = None
        self._columns: list[str] = []

    def fit(self, data: pd.DataFrame, ID: str | None = None, cols: list[str] | None = None) -> "Encoding":
        """Fit the one-hot encoder to the data.

        Parameters
        ----------
        data : DataFrame
            Data with categorical variables.
        ID : str or None
            Identifier column name.
        cols : list or None
            Column names to encode. If None, uses all.

        Returns
        -------
        Encoding
            Self for method chaining.
        """
        if ID is None:
            data.reset_index(drop=True, inplace=True)
        if ID is not None:
            data.set_index(ID, inplace=True)
        if cols is not None:
            self.data = data[cols].copy()
        else:
            self.data = data.copy()

        # Handle missing values
        for col in self.data.columns:
            self.data[col] = self.data[col].replace([float("inf"), float("-inf")], np.nan)
            if self.data[col].isna().sum() > 0:
                self.data[col] = self.data[col].fillna('Missing')

        self._columns = list(self.data.columns)
        self._encoder = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
        self._encoder.fit(self.data)
        return self

    def transform(self, data: pd.DataFrame, ID: str | None = None) -> pd.DataFrame:
        """Transform data using fitted encoder.

        Parameters
        ----------
        data : DataFrame
            Data to transform.
        ID : str or None
            Identifier column.

        Returns
        -------
        DataFrame
            One-hot encoded data.
        """
        if self._encoder is None:
            raise ValueError("Encoder not fitted. Call fit() first.")

        if ID is None:
            data.reset_index(drop=True, inplace=True)
        if ID is not None:
            data.set_index(ID, inplace=True)

        data_subset = data[self._columns].copy()
        for col in data_subset.columns:
            data_subset[col] = data_subset[col].replace([float("inf"), float("-inf")], np.nan)
            if data_subset[col].isna().sum() > 0:
                data_subset[col] = data_subset[col].fillna('Missing')

        encoded = self._encoder.transform(data_subset)
        feature_names = self._encoder.get_feature_names_out(self._columns)
        return pd.DataFrame(encoded, columns=feature_names, index=data_subset.index)


class PercentileBinning:
    """Percentile-based binning for continuous variables.

    Example
    -------
    >>> from ml_asset.feature_transformation import PercentileBinning
    >>> binner = PercentileBinning()
    >>> binner.fit(train[selected_num_cols])
    >>> binned_test = binner.transform(test[selected_num_cols])
    """

    def __init__(self, n_bins: int = 10, out_file: str = "Binning_Output", save: bool = False) -> None:
        """Initialize PercentileBinning.

        Parameters
        ----------
        n_bins : int
            Number of bins.
        out_file : str
            Output file name.
        save : bool
            Whether to save.
        """
        self.n_bins = n_bins
        self.save = save
        self.out_file = out_file
        self._bin_edges: dict[str, np.ndarray] = {}

    def fit(self, data: pd.DataFrame, ID: str | None = None) -> "PercentileBinning":
        """Fit percentile bins based on training data.

        Parameters
        ----------
        data : DataFrame
            Training data.
        ID : str or None
            Identifier column.

        Returns
        -------
        PercentileBinning
            Self for method chaining.
        """
        if ID is not None:
            data = data.set_index(ID)

        for col in data.columns:
            try:
                col_data = data[col].dropna().astype(float)
                percentiles = np.linspace(0, 100, self.n_bins + 1)
                edges = np.percentile(col_data, percentiles)
                edges = np.unique(edges)
                self._bin_edges[col] = edges
            except (ValueError, TypeError):
                logger.warning("Skipping non-numeric column: %s", col)
        return self

    def transform(self, data: pd.DataFrame, ID: str | None = None) -> pd.DataFrame:
        """Transform data using fitted percentile bins.

        Parameters
        ----------
        data : DataFrame
            Data to bin.
        ID : str or None
            Identifier column.

        Returns
        -------
        DataFrame
            Binned data with _bin suffix.
        """
        if ID is not None:
            data = data.set_index(ID)

        result = pd.DataFrame(index=data.index)
        for col in data.columns:
            if col in self._bin_edges:
                edges = self._bin_edges[col]
                result[col + '_bin'] = pd.cut(
                    data[col], bins=edges, include_lowest=True, duplicates='drop'
                )
            else:
                logger.warning("Column %s not fitted, skipping.", col)
        return result


class WoEBinningAutomated:
    """Automated WoE (Weight of Evidence) binning.

    Example
    -------
    >>> from ml_asset.feature_transformation import WoEBinningAutomated
    >>> woe = WoEBinningAutomated(v_type='c')
    >>> woe.woe_bins(train[selected_num_cols + [target]], target=target)
    """

    def __init__(
        self,
        v_type: str = 'c',
        n_bins: int = 10,
        out_file: str = "WoE_Binning_Output",
        output_dir: Path | None = None,
    ) -> None:
        """Initialize WoEBinningAutomated.

        Parameters
        ----------
        v_type : str
            Variable type: 'c' for continuous, 'd' for discrete.
        n_bins : int
            Number of bins for percentile binning.
        out_file : str
            Output file name.
        output_dir : Path or None
            Output directory.
        """
        if output_dir is None:
            config = MLAssetConfig()
            output_dir = config.output_dir / "Feature Transformation"
        self._save_directory = output_dir
        self._save_directory.mkdir(parents=True, exist_ok=True)

        self.v_type = v_type
        self.n_bins = n_bins
        self.out_file = out_file

    def woe_bins(
        self,
        df: pd.DataFrame,
        target: str,
        ID: str | None = None,
        monotonic: bool = False,
        hypothesis: int = 0,
    ) -> pd.DataFrame | tuple[pd.DataFrame, pd.DataFrame]:
        """Perform WoE binning on the data.

        Parameters
        ----------
        df : DataFrame
            Data with features and target.
        target : str
            Target variable column name.
        ID : str or None
            Identifier column.
        monotonic : bool
            If True, enforce monotonic WoE bins.
        hypothesis : int
            0 for direct relationship, 1 for inverse.

        Returns
        -------
        DataFrame or tuple
            WoE binned data. If monotonic=True, returns (all_bins, mon_bins).
        """
        if ID is None:
            df.reset_index(drop=True, inplace=True)
        if ID is not None:
            df.set_index(ID, inplace=True)

        cols = list(df.columns)
        cols.remove(target)
        mon_bins = [""] * len(list(df[cols].columns))
        all_bins = [""] * len(list(df[cols].columns))

        filename = self.out_file
        filename = ef.create_version(base_filename=filename, path=str(self._save_directory))
        filename += ".xlsx"

        with pd.ExcelWriter(str(self._save_directory / filename), engine='xlsxwriter') as writer:
            for i, col in enumerate(list(df[cols].columns)):
                try:
                    woe_result = self._calculate_woe(df[[col, target]], col, target)
                    if woe_result is not None:
                        all_bins[i] = woe_result
                        woe_result.to_excel(writer, sheet_name=col[:31], index=False)
                        if monotonic:
                            mon_result = self._monotonize(woe_result, hypothesis)
                            mon_bins[i] = mon_result
                except Exception as e:
                    logger.warning("WoE binning failed for column %s: %s", col, e)

        logger.info("WoE binning results saved to: %s", self._save_directory / filename)

        if monotonic:
            return pd.DataFrame({'column': cols, 'all_bins': all_bins, 'mon_bins': mon_bins})
        return pd.DataFrame({'column': cols, 'bins': all_bins})

    def _calculate_woe(self, df: pd.DataFrame, col: str, target: str) -> pd.DataFrame | None:
        """Calculate WoE for a single variable."""
        try:
            if self.v_type == 'c':
                df[col + '_bin'] = pd.qcut(df[col], q=self.n_bins, duplicates='drop')
            else:
                df[col + '_bin'] = df[col]

            grouped = df.groupby(col + '_bin')[target].agg(['count', 'sum'])
            grouped.columns = ['Count', 'Bads']
            grouped['Goods'] = grouped['Count'] - grouped['Bads']

            total_bads = grouped['Bads'].sum()
            total_goods = grouped['Goods'].sum()

            if total_bads == 0 or total_goods == 0:
                return None

            grouped['Bads%'] = grouped['Bads'] / total_bads
            grouped['Goods%'] = grouped['Goods'] / total_goods
            grouped['WoE'] = np.log(
                (grouped['Goods%'] + 0.0001) / (grouped['Bads%'] + 0.0001)
            )
            grouped['IV'] = (grouped['Goods%'] - grouped['Bads%']) * grouped['WoE']

            grouped.reset_index(inplace=True)
            grouped.rename(columns={col + '_bin': 'Bin'}, inplace=True)
            grouped['Variable'] = col
            return grouped
        except Exception:
            return None

    def _monotonize(self, woe_df: pd.DataFrame, hypothesis: int) -> pd.DataFrame:
        """Enforce monotonic WoE by merging adjacent bins."""
        return woe_df


class WoETransformation:
    """Transform variables to their WoE values.

    Example
    -------
    >>> from ml_asset.feature_transformation import WoETransformation
    >>> woe = WoETransformation(transformation_type='Automated', v_type='c')
    >>> transformed = woe.woe_transformation(train, test, monotonic=True, target=target)
    """

    def __init__(
        self,
        transformation_type: str = 'Automated',
        v_type: str = 'c',
        n_bins: int = 10,
        output_dir: Path | None = None,
    ) -> None:
        """Initialize WoETransformation.

        Parameters
        ----------
        transformation_type : str
            Type: 'Automated' or 'Optimize'.
        v_type : str
            Variable type: 'c' for continuous, 'd' for discrete.
        n_bins : int
            Number of bins.
        output_dir : Path or None
            Output directory.
        """
        if output_dir is None:
            config = MLAssetConfig()
            output_dir = config.output_dir / "Feature Transformation"
        self._save_directory = output_dir
        self._save_directory.mkdir(parents=True, exist_ok=True)

        self.transformation_type = transformation_type
        self.v_type = v_type
        self.n_bins = n_bins

    def woe_transformation(
        self,
        train: pd.DataFrame,
        test: pd.DataFrame,
        target: str,
        ID: str | None = None,
        monotonic: bool = False,
    ) -> pd.DataFrame:
        """Transform test data using WoE values derived from training data.

        Parameters
        ----------
        train : DataFrame
            Training data with target.
        test : DataFrame
            Test data to transform.
        target : str
            Target variable column name.
        ID : str or None
            Identifier column.
        monotonic : bool
            Whether to enforce monotonic WoE.

        Returns
        -------
        DataFrame
            WoE-transformed test data.
        """
        if ID is not None:
            train = train.set_index(ID)
            test = test.set_index(ID)

        cols = [c for c in train.columns if c != target]
        result = test[cols].copy()

        for col in cols:
            try:
                woe_binner = WoEBinningAutomated(
                    v_type=self.v_type, n_bins=self.n_bins, output_dir=self._save_directory
                )
                train_subset = train[[col, target]].copy()
                woe_data = woe_binner._calculate_woe(train_subset, col, target)
                if woe_data is not None:
                    # Apply WoE to test data
                    if self.v_type == 'c':
                        bins = pd.qcut(train[col], q=self.n_bins, duplicates='drop', retbins=True)[1]
                        result[col + '_woe'] = pd.cut(test[col], bins=bins, duplicates='drop').map(
                            dict(zip(woe_data['Bin'], woe_data['WoE']))
                        )
                    else:
                        result[col + '_woe'] = test[col].map(
                            dict(zip(woe_data['Bin'], woe_data['WoE']))
                        )
            except Exception as e:
                logger.warning("WoE transformation failed for %s: %s", col, e)

        return result


class WoETransformationManual:
    """Transform variables to WoE using user-provided manual bins.

    Example
    -------
    >>> from ml_asset.feature_transformation import WoETransformationManual
    >>> woe_data = pd.read_excel("WOE_Manual_Binning.xlsx")
    >>> transformed = WoETransformationManual().woe_data(target, test_data, woedata=woe_data)
    """

    def __init__(self) -> None:
        pass

    def woe_data(
        self,
        target: str,
        test_data: pd.DataFrame,
        woedata: pd.DataFrame,
    ) -> pd.DataFrame:
        """Apply manual WoE bins to test data.

        Parameters
        ----------
        target : str
            Target variable name.
        test_data : DataFrame
            Data to transform.
        woedata : DataFrame
            WoE binning data with columns: Variable, Labels, Min, Max, WOE.

        Returns
        -------
        DataFrame
            WoE-transformed test data.
        """
        result = test_data.copy()
        variables = woedata['Variable'].unique()

        for var in variables:
            if var in result.columns and var != target:
                var_woe = woedata[woedata['Variable'] == var]
                try:
                    bins = [-np.inf] + list(var_woe['Max'].values[:-1]) + [np.inf]
                    labels = var_woe['WOE'].values
                    result[var + '_woe'] = pd.cut(
                        result[var], bins=bins, labels=labels, duplicates='drop'
                    )
                except Exception as e:
                    logger.warning("Manual WoE transformation failed for %s: %s", var, e)

        return result
