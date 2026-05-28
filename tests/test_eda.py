"""Tests for the EDA module."""
import numpy as np
import pandas as pd
import pytest

from ml_asset.eda import ModelEDA


class TestDataSplit:
    """Test data_split method."""

    def test_data_split_random(self, sample_credit_data, tmp_output_dir):
        """Verify sizes and no data loss with random split."""
        eda = ModelEDA(output_dir=tmp_output_dir / "EDA")
        train, test = eda.data_split(sample_credit_data.copy(), method='random', test_size=0.25)

        # Total rows should be preserved
        assert len(train) + len(test) == len(sample_credit_data)
        # Approximate split ratio
        assert abs(len(test) / len(sample_credit_data) - 0.25) < 0.05

    def test_data_split_stratify(self, sample_credit_data, tmp_output_dir):
        """Verify target distribution is preserved in stratified split."""
        eda = ModelEDA(output_dir=tmp_output_dir / "EDA")
        train, test = eda.data_split(
            sample_credit_data.copy(), method='stratify', test_size=0.25, strata=['target']
        )

        # Target distribution should be similar
        train_rate = train['target'].mean()
        test_rate = test['target'].mean()
        overall_rate = sample_credit_data['target'].mean()

        assert abs(train_rate - overall_rate) < 0.05
        assert abs(test_rate - overall_rate) < 0.05

    def test_data_split_out_of_time(self, tmp_output_dir):
        """Verify out-of-time split works correctly."""
        np.random.seed(42)
        data = pd.DataFrame({
            'date': pd.date_range('2020-01-01', periods=100, freq='D'),
            'value': np.random.randn(100),
            'target': np.random.randint(0, 2, 100),
        })
        eda = ModelEDA(output_dir=tmp_output_dir / "EDA")
        train, test = eda.data_split(
            data.copy(), method='out_of_time', date_column='date', split_date='2020-03-01'
        )

        assert len(train) + len(test) == len(data)
        assert len(train) > 0
        assert len(test) > 0


class TestUnivariateAnalysis:
    """Test univariate_analysis method."""

    def test_univariate_analysis(self, sample_credit_data, tmp_output_dir):
        """Verify output structure (categorical, continuous, var_list)."""
        eda = ModelEDA(output_dir=tmp_output_dir / "EDA")
        categorical, continuous, var_list = eda.univariate_analysis(
            data=sample_credit_data.copy(), ID='id', missing_cutoff=10, n_levels=20
        )

        # Should return DataFrames and a list
        assert isinstance(categorical, pd.DataFrame)
        assert isinstance(continuous, pd.DataFrame)
        assert isinstance(var_list, list)

        # continuous should have common stats columns
        if len(continuous) > 0:
            assert 'Variable' in continuous.columns
            assert 'Mean' in continuous.columns
            assert 'Missing%' in continuous.columns

        # var_list should contain variable names
        assert len(var_list) > 0


class TestImpute:
    """Test impute method."""

    def test_impute_mean(self, sample_credit_data, tmp_output_dir):
        """Verify no nulls remain after mean imputation."""
        # Introduce missing values
        data = sample_credit_data.copy()
        data.loc[0:10, 'income'] = np.nan
        data.loc[5:15, 'debt_ratio'] = np.nan

        eda = ModelEDA(output_dir=tmp_output_dir / "EDA")
        train_imputed, test_imputed = eda.impute(
            df_train=data, target='target', ID='id', method='mean'
        )

        # No nulls in numeric columns
        numeric_cols = train_imputed.select_dtypes(include=[np.number]).columns
        assert train_imputed[numeric_cols].isna().sum().sum() == 0


class TestOutlierTreatment:
    """Test outlier_treatment method."""

    def test_outlier_treatment_cap_floor(self, sample_credit_data, tmp_output_dir):
        """Verify values are within bounds after capping and flooring."""
        eda = ModelEDA(output_dir=tmp_output_dir / "EDA")
        data = sample_credit_data.copy()
        numeric_cols = ['income', 'debt_ratio', 'loan_amount']

        train_treated, test_treated, _, _ = eda.outlier_treatment(
            train_data=data, method='cap_floor', strata=[0.05, 0.95], target='target'
        )

        for col in numeric_cols:
            lower = data[col].quantile(0.05)
            upper = data[col].quantile(0.95)
            assert train_treated[col].min() >= lower - 1e-10
            assert train_treated[col].max() <= upper + 1e-10
