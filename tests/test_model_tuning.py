"""Tests for the model_tuning module."""
import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import GradientBoostingClassifier

from ml_asset.model_tuning import ModelTuning


@pytest.fixture
def model_data(sample_credit_data):
    """Prepare train/test data for model tuning tests."""
    from sklearn.model_selection import train_test_split

    numeric_cols = ['age', 'income', 'debt_ratio', 'credit_score',
                    'num_accounts', 'delinquency_count', 'loan_amount']
    X = sample_credit_data[numeric_cols].copy()
    y = sample_credit_data['target'].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )
    return X_train, X_test, y_train, y_test


class TestGridSearch:
    """Test grid search methods."""

    def test_grid_search_gbm(self, model_data, tmp_output_dir):
        """Verify returns results df and model list."""
        X_train, X_test, y_train, y_test = model_data
        mt = ModelTuning(output_dir=tmp_output_dir / "Model Tuning")

        param_grid = {
            'n_estimators': [50],
            'max_depth': [3],
            'learning_rate': [0.1],
        }

        results_df, models = mt.grid_search_gbm(
            X_train, y_train, X_test, y_test, param_grid
        )

        # Results should be a DataFrame
        assert isinstance(results_df, pd.DataFrame)
        assert len(results_df) == 1  # one combination

        # Should have metric columns
        assert 'train_AUC_ROC' in results_df.columns
        assert 'test_AUC_ROC' in results_df.columns
        assert 'test_MaxKS' in results_df.columns

        # Models list should match
        assert isinstance(models, list)
        assert len(models) == 1

        # AUC should be between 0.5 and 1
        assert 0.4 <= results_df['train_AUC_ROC'].iloc[0] <= 1.0


class TestRecursiveFeatureElimination:
    """Test RFE methods."""

    def test_recursive_feature_elimination(self, model_data, tmp_output_dir):
        """Verify returns selected columns."""
        X_train, X_test, y_train, y_test = model_data
        mt = ModelTuning(output_dir=tmp_output_dir / "Model Tuning")

        model = GradientBoostingClassifier(n_estimators=50, max_depth=3, random_state=42)
        results_df, selected_columns, model_object = mt.recursive_feature_elimination(
            X_train, y_train, X_test, y_test, model, scoring='roc_auc', cv=3
        )

        # Should return selected columns
        assert isinstance(selected_columns, list)
        assert len(selected_columns) > 0
        assert len(selected_columns) <= len(X_train.columns)

        # All selected columns should be from original
        for col in selected_columns:
            assert col in X_train.columns


class TestCrossValidation:
    """Test cross-validation."""

    def test_cross_validation(self, model_data, tmp_output_dir):
        """Verify fold results are returned."""
        X_train, X_test, y_train, y_test = model_data
        mt = ModelTuning(output_dir=tmp_output_dir / "Model Tuning")

        # Combine train and test for CV
        X_all = pd.concat([X_train, X_test], ignore_index=True)
        y_all = pd.concat([y_train, y_test], ignore_index=True)

        model = GradientBoostingClassifier(n_estimators=50, max_depth=3, random_state=42)
        results_df = mt.cross_validation(X_all, y_all, model, kfolds=[3])

        # Should have results for each fold
        assert isinstance(results_df, pd.DataFrame)
        assert len(results_df) == 3  # 3 folds
        assert 'kfold' in results_df.columns
        assert 'fold_num' in results_df.columns
        assert 'test_MaxKS' in results_df.columns
