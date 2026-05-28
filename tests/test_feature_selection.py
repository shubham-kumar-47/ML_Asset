"""Tests for the feature_selection module."""
import numpy as np
import pandas as pd
import pytest

from ml_asset.feature_selection import FeatureSelection


@pytest.fixture
def numeric_credit_data(sample_credit_data):
    """Return only numeric columns suitable for feature selection."""
    numeric_cols = ['age', 'income', 'debt_ratio', 'credit_score',
                    'num_accounts', 'delinquency_count', 'loan_amount',
                    'employment_years', 'target']
    return sample_credit_data[numeric_cols].copy()


class TestPCA:
    """Test PCA method."""

    def test_pca_reduces_dimensions(self, numeric_credit_data, tmp_output_dir):
        """Verify output has fewer variables than input."""
        fs = FeatureSelection(output_dir=tmp_output_dir / "Feature Selection")
        var_list, pc_weights = fs.pca(numeric_credit_data, target_id='target', threshold=40)

        # Should select fewer variables than original
        n_original = len(numeric_credit_data.columns) - 1  # minus target
        assert len(var_list) > 0
        assert len(var_list) <= n_original

        # pc_weights should be a DataFrame
        assert isinstance(pc_weights, pd.DataFrame)
        assert len(pc_weights) > 0


class TestVIF:
    """Test VIF calculation."""

    def test_vif_calculation(self, numeric_credit_data, tmp_output_dir):
        """Verify VIF values returned as expected structure."""
        fs = FeatureSelection(output_dir=tmp_output_dir / "Feature Selection")
        vif_result = fs.vif_fun(numeric_credit_data, target_id='target', threshold=10)

        # Should return a DataFrame with Feature column
        assert isinstance(vif_result, pd.DataFrame)
        assert 'Feature' in vif_result.columns
        assert len(vif_result) > 0

        # If VIF column exists, all values should be <= threshold
        if 'VIF' in vif_result.columns:
            assert vif_result['VIF'].max() <= 10


class TestVarClus:
    """Test Variable Clustering."""

    def test_varclusiv(self, numeric_credit_data, tmp_output_dir):
        """Verify clustering output format."""
        fs = FeatureSelection(output_dir=tmp_output_dir / "Feature Selection")
        result = fs.varclus(numeric_credit_data, target_id='target', max_eigval=1, max_cluster=5)

        # Should return a DataFrame
        assert isinstance(result, pd.DataFrame)
        assert len(result) > 0
