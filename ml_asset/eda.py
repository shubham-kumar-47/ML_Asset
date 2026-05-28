"""Exploratory Data Analysis module for ML Asset Accelerator.

This module contains functions for:
- Data Train/Test split (Random, Stratified, Out of time)
- Univariate Analysis
- Missing Value imputation (mean, median, knn, mice)
- Outlier Treatment (Capping/flooring, KMeans, Z-score)
- Correlation plot generation
- Bivariate Analysis
"""
from __future__ import annotations

import logging
import os
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import packaging.version
import pandas as pd
from scipy.stats import kurtosis, skew
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

from ml_asset.config import MLAssetConfig
from ml_asset.excel_formatting import ExcelFormatter as ef

logger = logging.getLogger(__name__)
warnings.filterwarnings("ignore")


class ModelEDA:
    """Exploratory Data Analysis class.

    Contains functions for data splitting, univariate analysis,
    imputation, outlier treatment, correlation, and bivariate analysis.

    Example
    -------
    >>> from ml_asset.eda import ModelEDA
    >>> eda_obj = ModelEDA()
    >>> train, test = eda_obj.data_split(data, method='stratify', test_size=0.25, strata=[target])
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
        """Initialize ModelEDA.

        Parameters
        ----------
        output_dir : Path or None
            Output directory. If None, uses config default.
        """
        if output_dir is None:
            config = MLAssetConfig()
            output_dir = config.output_dir / "EDA"
        self._save_directory = output_dir
        self._save_directory.mkdir(parents=True, exist_ok=True)

    @classmethod
    def ensure_directories(cls, output_dir: Path | None = None) -> Path:
        """Create output directories if they don't exist."""
        if output_dir is None:
            config = MLAssetConfig()
            output_dir = config.output_dir / "EDA"
        output_dir.mkdir(parents=True, exist_ok=True)
        return output_dir

    @classmethod
    def __reset_header_default(cls) -> None:
        """Reset pandas Excel header formatting."""
        version = packaging.version.parse(pd.__version__)
        if version < packaging.version.parse('0.18'):
            pd.pandas.core.format = None  # type: ignore[attr-defined]
        elif version < packaging.version.parse('0.20'):
            pd.pandas.formats.format = None  # type: ignore[attr-defined]
        else:
            pd.pandas.io.formats.excel = None  # type: ignore[attr-defined]

    def final_var_selection(
        self,
        var_selection_Data: pd.DataFrame,
        variable_col_name: str = 'Variable',
        var_select_name: str = 'Var_Select',
        variable_selection_label: str = 'Y',
        file_name: str = "Categorical",
    ) -> list[str]:
        """Select variables based on flag and save to CSV.

        Parameters
        ----------
        var_selection_Data : DataFrame
            Data with variable selection flags.
        variable_col_name : str
            Name of the variable column.
        var_select_name : str
            Name of the selection flag column.
        variable_selection_label : str
            Label to filter on.
        file_name : str
            Output file name.

        Returns
        -------
        list
            Selected variable names.
        """
        var_list = var_selection_Data.loc[
            var_selection_Data[var_select_name] == variable_selection_label, variable_col_name
        ].to_list()
        pd.DataFrame(var_list, columns=["Variable"]).to_csv(
            self._save_directory / (file_name + ".csv")
        )
        return var_list

    def data_split(
        self,
        dataset: pd.DataFrame,
        method: str = 'random',
        test_size: float = 0.25,
        strata: list[str] | None = None,
        date_column: str | None = None,
        split_date: str | None = None,
        random_state: int = 42,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Split data into training and test sets.

        Parameters
        ----------
        dataset : DataFrame
            Data to split.
        method : str
            Split method: 'random', 'stratify', or 'out_of_time'.
        test_size : float
            Proportion of test data (0 to 1).
        strata : list or None
            Columns to stratify on.
        date_column : str or None
            Column with dates for out-of-time split.
        split_date : str or None
            Date string for out-of-time split.
        random_state : int
            Random seed.

        Returns
        -------
        tuple of (DataFrame, DataFrame)
            Training and test data.
        """
        if method == 'random':
            train, test = train_test_split(
                dataset, test_size=test_size, random_state=random_state
            )
        elif method == 'stratify':
            if strata is None:
                raise ValueError("strata parameter required for stratified split")
            train, test = train_test_split(
                dataset, test_size=test_size, random_state=random_state,
                stratify=dataset[strata]
            )
        elif method == 'out_of_time':
            if date_column is None or split_date is None:
                raise ValueError("date_column and split_date required for out_of_time split")
            dataset[date_column] = pd.to_datetime(dataset[date_column])
            split_dt = pd.to_datetime(split_date)
            train = dataset[dataset[date_column] < split_dt].copy()
            test = dataset[dataset[date_column] >= split_dt].copy()
        else:
            raise ValueError(f"Invalid method: {method}. Choose 'random', 'stratify', or 'out_of_time'.")

        train.reset_index(drop=True, inplace=True)
        test.reset_index(drop=True, inplace=True)

        logger.info("Data split complete. Train: %d rows, Test: %d rows", len(train), len(test))
        return train, test

    def univariate_analysis(
        self,
        data: pd.DataFrame,
        ID: str | None = None,
        missing_cutoff: float = 10,
        n_levels: int = 20,
        perc_cutoff: list[float] | None = None,
    ) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
        """Perform univariate analysis on the data.

        Parameters
        ----------
        data : DataFrame
            Input data.
        ID : str or None
            Identifier column to exclude.
        missing_cutoff : float
            Maximum missing percentage allowed (0-100).
        n_levels : int
            Max unique values threshold to classify as categorical.
        perc_cutoff : list
            Percentile cutoff values [lower, upper].

        Returns
        -------
        tuple of (DataFrame, DataFrame, list)
            Categorical summary, continuous summary, selected variable list.
        """
        if perc_cutoff is None:
            perc_cutoff = [5, 95]

        if ID is not None:
            data = data.drop(columns=[ID], errors='ignore')

        # Separate categorical and continuous
        numerics = ['int16', 'int32', 'int64', 'float16', 'float32', 'float64']
        num_data = data.select_dtypes(include=numerics)
        cat_data = data.select_dtypes(exclude=numerics)

        # Also treat numeric with few unique values as categorical
        for col in num_data.columns:
            if num_data[col].nunique() <= n_levels:
                cat_data[col] = num_data[col]
                num_data = num_data.drop(columns=[col])

        # Continuous variable summary
        continuous_summary = pd.DataFrame()
        if len(num_data.columns) > 0:
            stats_list = []
            for col in num_data.columns:
                col_data = num_data[col]
                stats = {
                    'Variable': col,
                    'Count': col_data.count(),
                    'Missing': col_data.isna().sum(),
                    'Missing%': round(col_data.isna().sum() / len(col_data) * 100, 2),
                    'Mean': round(col_data.mean(), 4) if col_data.count() > 0 else np.nan,
                    'Std': round(col_data.std(), 4) if col_data.count() > 0 else np.nan,
                    'Min': col_data.min(),
                    f'P{perc_cutoff[0]}': col_data.quantile(perc_cutoff[0] / 100) if col_data.count() > 0 else np.nan,
                    'P25': col_data.quantile(0.25) if col_data.count() > 0 else np.nan,
                    'Median': col_data.median(),
                    'P75': col_data.quantile(0.75) if col_data.count() > 0 else np.nan,
                    f'P{perc_cutoff[1]}': col_data.quantile(perc_cutoff[1] / 100) if col_data.count() > 0 else np.nan,
                    'Max': col_data.max(),
                    'Skewness': round(skew(col_data.dropna()), 4) if col_data.count() > 0 else np.nan,
                    'Kurtosis': round(kurtosis(col_data.dropna()), 4) if col_data.count() > 0 else np.nan,
                    'Unique': col_data.nunique(),
                }
                stats_list.append(stats)
            continuous_summary = pd.DataFrame(stats_list)

        # Categorical variable summary
        categorical_summary = pd.DataFrame()
        if len(cat_data.columns) > 0:
            cat_stats_list = []
            for col in cat_data.columns:
                col_data = cat_data[col]
                cat_stats = {
                    'Variable': col,
                    'Count': col_data.count(),
                    'Missing': col_data.isna().sum(),
                    'Missing%': round(col_data.isna().sum() / len(col_data) * 100, 2),
                    'Unique': col_data.nunique(),
                    'Mode': col_data.mode().iloc[0] if len(col_data.mode()) > 0 else np.nan,
                    'Mode_Freq': col_data.value_counts().iloc[0] if col_data.count() > 0 else 0,
                }
                cat_stats_list.append(cat_stats)
            categorical_summary = pd.DataFrame(cat_stats_list)

        # Variable selection based on missing cutoff
        var_list = []
        if len(continuous_summary) > 0:
            var_list.extend(
                continuous_summary[continuous_summary['Missing%'] <= missing_cutoff]['Variable'].tolist()
            )
        if len(categorical_summary) > 0:
            var_list.extend(
                categorical_summary[categorical_summary['Missing%'] <= missing_cutoff]['Variable'].tolist()
            )

        logger.info(
            "Univariate analysis: %d categorical, %d continuous, %d selected variables",
            len(categorical_summary), len(continuous_summary), len(var_list),
        )
        return categorical_summary, continuous_summary, var_list

    def impute(
        self,
        df_train: pd.DataFrame,
        target: str,
        ID: str | None = None,
        df_test: pd.DataFrame | None = None,
        method: str = 'mean',
        strata: int = 50,
        kn_n: int = 5,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Impute missing values in data.

        Parameters
        ----------
        df_train : DataFrame
            Training data.
        target : str
            Target variable name.
        ID : str or None
            Identifier column.
        df_test : DataFrame or None
            Test data. If None, uses train.
        method : str
            Imputation method: 'mean', 'median', 'knn', 'mice', or 'all'.
        strata : int
            Percentage of data to keep (for large datasets).
        kn_n : int
            Number of neighbors for KNN imputation.

        Returns
        -------
        tuple of (DataFrame, DataFrame)
            Imputed training and test data.
        """
        if df_test is None:
            df_test = df_train.copy()

        train_data = df_train.copy()
        test_data = df_test.copy()

        if ID is not None:
            train_id = train_data[ID]
            test_id = test_data[ID]
            train_data = train_data.drop(columns=[ID])
            test_data = test_data.drop(columns=[ID])

        # Identify numeric columns with missing values
        numerics = ['int16', 'int32', 'int64', 'float16', 'float32', 'float64']
        num_cols = train_data.select_dtypes(include=numerics).columns.tolist()
        if target in num_cols:
            num_cols.remove(target)

        missing_cols = [col for col in num_cols if train_data[col].isna().sum() > 0]

        if method == 'mean':
            for col in missing_cols:
                fill_value = train_data[col].mean()
                train_data[col] = train_data[col].fillna(fill_value)
                test_data[col] = test_data[col].fillna(fill_value)
        elif method == 'median':
            for col in missing_cols:
                fill_value = train_data[col].median()
                train_data[col] = train_data[col].fillna(fill_value)
                test_data[col] = test_data[col].fillna(fill_value)
        elif method in ('knn', 'mice', 'all'):
            try:
                from impyute.imputation.cs import fast_knn, mice
            except ImportError:
                logger.error(
                    "impyute package is required for KNN/MICE imputation. "
                    "Install with: pip install impyute"
                )
                raise ImportError(
                    "impyute is required for KNN/MICE imputation. "
                    "Install with: pip install impyute"
                )

            if method == 'knn':
                x = missing_cols
                imputed_train = fast_knn(train_data[x].values, k=kn_n)
                imputed_test = fast_knn(test_data[x].values, k=kn_n)
                train_data[x] = imputed_train
                test_data[x] = imputed_test
            elif method == 'mice':
                x = missing_cols
                imputed_train = mice(train_data[x].values)
                imputed_test = mice(test_data[x].values)
                train_data[x] = imputed_train
                test_data[x] = imputed_test
            elif method == 'all':
                # Mean imputation as default for 'all'
                for col in missing_cols:
                    fill_value = train_data[col].mean()
                    train_data[col] = train_data[col].fillna(fill_value)
                    test_data[col] = test_data[col].fillna(fill_value)

        if ID is not None:
            train_data[ID] = train_id.values
            test_data[ID] = test_id.values

        logger.info("Imputation complete using method: %s", method)
        return train_data, test_data

    def outlier_treatment(
        self,
        train_data: pd.DataFrame,
        test_data: pd.DataFrame | None = None,
        method: str = 'cap_floor',
        strata: list[float] | None = None,
        ID: str | None = None,
        target: str | None = None,
        outlier_pct: float = 0.05,
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Treat outliers in the data.

        Parameters
        ----------
        train_data : DataFrame
            Training data.
        test_data : DataFrame or None
            Test data. If None, uses train.
        method : str
            Method: 'cap_floor', 'kmeans', or 'zscore'.
        strata : list
            Lower and upper percentile bounds for cap_floor [lower, upper].
        ID : str or None
            Identifier column.
        target : str or None
            Target variable name (excluded from treatment).
        outlier_pct : float
            Percentage of outliers to remove for kmeans method.

        Returns
        -------
        tuple of (DataFrame, DataFrame, DataFrame, DataFrame)
            (train_treated, test_treated, train_excluded, test_excluded)
        """
        if strata is None:
            strata = [0.05, 0.95]
        if test_data is None:
            test_data = train_data.copy()

        train = train_data.copy()
        test = test_data.copy()

        # Identify numeric columns
        numerics = ['int16', 'int32', 'int64', 'float16', 'float32', 'float64']
        num_cols = train.select_dtypes(include=numerics).columns.tolist()
        if target and target in num_cols:
            num_cols.remove(target)
        if ID and ID in num_cols:
            num_cols.remove(ID)

        train_excluded = pd.DataFrame()
        test_excluded = pd.DataFrame()

        if method == 'cap_floor':
            lower_pct, upper_pct = strata[0], strata[1]
            for col in num_cols:
                lower_bound = train[col].quantile(lower_pct)
                upper_bound = train[col].quantile(upper_pct)
                train[col] = train[col].clip(lower=lower_bound, upper=upper_bound)
                test[col] = test[col].clip(lower=lower_bound, upper=upper_bound)

        elif method == 'zscore':
            for col in num_cols:
                mean_val = train[col].mean()
                std_val = train[col].std()
                if std_val > 0:
                    z_scores = (train[col] - mean_val) / std_val
                    outlier_mask = z_scores.abs() > 3
                    train_excluded = pd.concat([train_excluded, train[outlier_mask]])
                    train = train[~outlier_mask]

                    z_scores_test = (test[col] - mean_val) / std_val
                    outlier_mask_test = z_scores_test.abs() > 3
                    test_excluded = pd.concat([test_excluded, test[outlier_mask_test]])
                    test = test[~outlier_mask_test]

        elif method == 'kmeans':
            scaler = MinMaxScaler()
            train_scaled = pd.DataFrame(
                scaler.fit_transform(train[num_cols]),
                columns=num_cols, index=train.index,
            )
            kmeans = KMeans(n_clusters=2, random_state=42, n_init=10)
            train_scaled['cluster'] = kmeans.fit_predict(train_scaled)

            # Identify the smaller cluster as outliers
            cluster_counts = train_scaled['cluster'].value_counts()
            outlier_cluster = cluster_counts.idxmin()
            outlier_mask = train_scaled['cluster'] == outlier_cluster

            if outlier_mask.sum() <= len(train) * outlier_pct:
                train_excluded = train[outlier_mask]
                train = train[~outlier_mask]

        logger.info("Outlier treatment complete using method: %s", method)
        return train, test, train_excluded, test_excluded

    def correlation(
        self,
        dataset: pd.DataFrame,
    ) -> pd.io.formats.style.Styler:
        """Generate correlation matrix and save to Excel.

        Parameters
        ----------
        dataset : DataFrame
            Input data.

        Returns
        -------
        Styler
            Styled correlation matrix.
        """
        dataset.drop_duplicates(inplace=True)
        dataset = dataset.replace(np.Inf, -888888)
        dataset = dataset.replace(-np.Inf, -888888)

        numerics = ['int16', 'int32', 'int64', 'float16', 'float32', 'float64']
        num_var = dataset.select_dtypes(include=numerics)
        df_continuous = num_var
        corr = df_continuous.corr()
        corr = corr.round(2)
        corr_result = corr.style.background_gradient(cmap='coolwarm')

        filename = 'Correlation_Table'
        filename = ef.create_version(base_filename=filename, path=str(self._save_directory))
        filename += '.xlsx'

        corr_result.to_excel(str(self._save_directory / filename))
        logger.info("Correlation table saved to %s", self._save_directory / filename)

        return corr_result
