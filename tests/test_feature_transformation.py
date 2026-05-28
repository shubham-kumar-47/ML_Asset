"""Tests for the feature_transformation module."""
import numpy as np
import pandas as pd
import pytest

from ml_asset.feature_transformation import (
    PercentileBinning,
    Encoding,
    VariableTransformation,
    WoEBinningAutomated,
    WoETransformation,
)


@pytest.fixture
def numeric_train_test(sample_credit_data):
    """Return numeric train/test data for transformation tests."""
    from sklearn.model_selection import train_test_split
    numeric_cols = ['income', 'debt_ratio', 'credit_score', 'loan_amount']
    train, test = train_test_split(sample_credit_data, test_size=0.25, random_state=42)
    return train[numeric_cols].copy(), test[numeric_cols].copy()


class TestVariableTransformation:
    """Test VariableTransformation class."""

    def test_variable_transformation_log(self, numeric_train_test, tmp_output_dir):
        """Verify log transform is applied correctly."""
        train, test = numeric_train_test
        # Ensure all positive values for log
        train = train.clip(lower=0.01)
        test = test.clip(lower=0.01)

        trans = VariableTransformation(
            train, test, transform_var='Log',
            output_dir=tmp_output_dir / "Feature Transformation",
        )
        result = trans.variable_transformation()

        # Result should have _log suffix columns
        log_cols = [c for c in result.columns if '_log' in c]
        assert len(log_cols) > 0
        # Log values should be finite
        assert result[log_cols].replace([np.inf, -np.inf], np.nan).notna().all().all()


class TestEncoding:
    """Test Encoding class."""

    def test_encoding_onehot(self, sample_credit_data):
        """Verify encoding produces correct dummy columns."""
        from sklearn.model_selection import train_test_split
        train, test = train_test_split(sample_credit_data, test_size=0.25, random_state=42)

        cat_cols = ['category_a', 'category_b']
        encoder = Encoding()
        encoder.fit(train[cat_cols].copy())
        result = encoder.transform(test[cat_cols].copy())

        # Should have more columns than original (one-hot encoded)
        assert len(result.columns) > len(cat_cols)
        # All values should be 0 or 1
        assert result.isin([0, 1]).all().all()
        # Should have columns for each category
        assert any('category_a' in col for col in result.columns)
        assert any('category_b' in col for col in result.columns)


class TestBinningPerc:
    """Test PercentileBinning class."""

    def test_binning_percentile(self, numeric_train_test):
        """Verify bins are created correctly."""
        train, test = numeric_train_test

        binner = PercentileBinning(n_bins=5)
        binner.fit(train)
        result = binner.transform(test)

        # Should have _bin suffix columns
        bin_cols = [c for c in result.columns if '_bin' in c]
        assert len(bin_cols) > 0
        # Binned columns should be categorical/interval type
        for col in bin_cols:
            assert result[col].dtype.name == 'category'


class TestWoEBinning:
    """Test WoEBinningAutomated class."""

    def test_woe_binning_automated(self, sample_credit_data, tmp_output_dir):
        """Verify WoE values are computed."""
        numeric_cols = ['income', 'debt_ratio', 'credit_score']
        data = sample_credit_data[numeric_cols + ['target']].copy()

        woe = WoEBinningAutomated(
            v_type='c', n_bins=5,
            output_dir=tmp_output_dir / "Feature Transformation",
        )
        result = woe.woe_bins(data, target='target')

        # Should return a DataFrame
        assert isinstance(result, pd.DataFrame)
        assert len(result) > 0
        assert 'column' in result.columns


class TestWoETransformation:
    """Test WoETransformation class."""

    def test_woe_transformation(self, sample_credit_data, tmp_output_dir):
        """Verify transformed output has correct shape."""
        from sklearn.model_selection import train_test_split
        numeric_cols = ['income', 'debt_ratio']
        data = sample_credit_data[numeric_cols + ['target']].copy()
        train, test = train_test_split(data, test_size=0.25, random_state=42)

        woe_trans = WoETransformation(
            transformation_type='Automated', v_type='c', n_bins=5,
            output_dir=tmp_output_dir / "Feature Transformation",
        )
        result = woe_trans.woe_transformation(train, test, target='target')

        # Should return a DataFrame with at least the original columns
        assert isinstance(result, pd.DataFrame)
        assert len(result) == len(test)
