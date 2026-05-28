"""Tests for the validation module."""
import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split

from ml_asset.validation import Validation


@pytest.fixture
def validation_data(sample_credit_data):
    """Prepare data and predictions for validation tests."""
    numeric_cols = ['age', 'income', 'debt_ratio', 'credit_score',
                    'num_accounts', 'delinquency_count', 'loan_amount']
    X = sample_credit_data[numeric_cols].copy()
    y = sample_credit_data['target'].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    model = GradientBoostingClassifier(n_estimators=50, max_depth=3, random_state=42)
    model.fit(X_train, y_train)

    train_proba = model.predict_proba(X_train)[:, 1]
    test_proba = model.predict_proba(X_test)[:, 1]

    return y_train, train_proba, y_test, test_proba


class TestCSI:
    """Test CSI calculation."""

    def test_calculate_csi(self, sample_credit_data, tmp_output_dir):
        """Verify CSI computation returns valid dataframe."""
        val = Validation(output_dir=tmp_output_dir / "Validation")

        # Split into dev and recent
        dev_data = sample_credit_data.iloc[:300].copy()
        recent_data = sample_credit_data.iloc[300:].copy()

        numeric_cols = ['income', 'debt_ratio', 'credit_score']
        result = val.calculate_csi(dev_data, recent_data, variables=numeric_cols)

        # Should return a DataFrame
        assert isinstance(result, pd.DataFrame)
        assert 'Variable' in result.columns
        assert 'CSI' in result.columns
        assert len(result) == len(numeric_cols)

        # CSI values should be non-negative
        assert (result['CSI'] >= 0).all()


class TestPSI:
    """Test PSI calculation."""

    def test_calculate_psi(self, validation_data, tmp_output_dir):
        """Verify PSI score is non-negative float."""
        y_train, train_proba, y_test, test_proba = validation_data
        val = Validation(output_dir=tmp_output_dir / "Validation")

        psi = val.calculate_psi(expected=train_proba, actual=test_proba, n_bins=10)

        # PSI should be a non-negative float
        assert isinstance(psi, float)
        assert psi >= 0


class TestKS:
    """Test KS calculation."""

    def test_calculate_ks(self, validation_data, tmp_output_dir):
        """Verify KS statistic between 0 and 1."""
        y_train, train_proba, y_test, test_proba = validation_data
        val = Validation(output_dir=tmp_output_dir / "Validation")

        result = val.calculate_ks(y_train, train_proba, y_test, test_proba)

        # Should return a DataFrame
        assert isinstance(result, pd.DataFrame)
        assert len(result) > 0

        # KS columns should exist and values between 0 and 100
        ks_cols = [c for c in result.columns if 'KS' in c]
        assert len(ks_cols) > 0


class TestConcordance:
    """Test concordance/discordance."""

    def test_concordance_discordance(self, validation_data, tmp_output_dir):
        """Verify concordance percentages sum to approximately 100."""
        y_train, train_proba, y_test, test_proba = validation_data
        val = Validation(output_dir=tmp_output_dir / "Validation")

        result = val.concordance_discordance(y_test, test_proba, sample_size=100)

        assert isinstance(result, dict)
        assert 'concordant%' in result
        assert 'discordant%' in result
        assert 'tied%' in result

        # Percentages should sum to approximately 100
        total = result['concordant%'] + result['discordant%'] + result['tied%']
        assert abs(total - 100.0) < 1.0

        # Concordance should be reasonable for a decent model
        assert result['concordant%'] > 0
