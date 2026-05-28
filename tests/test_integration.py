"""Integration test - end-to-end pipeline."""
import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import GradientBoostingClassifier

from ml_asset.config import MLAssetConfig
from ml_asset.eda import model_EDA
from ml_asset.feature_selection import feature_selection
from ml_asset.feature_transformation import Variable_Transformation
from ml_asset.model_tuning import model_tuning
from ml_asset.validation import validation


@pytest.mark.slow
class TestIntegration:
    """End-to-end integration test."""

    def test_full_pipeline(self, sample_credit_data, tmp_output_dir):
        """Run complete pipeline on synthetic data.

        Steps: data split -> EDA -> feature selection -> transformation ->
        model training -> validation
        """
        config = MLAssetConfig(output_dir=tmp_output_dir)
        config.ensure_directories()

        target = 'target'
        ID = 'id'
        numeric_cols = ['age', 'income', 'debt_ratio', 'credit_score',
                        'num_accounts', 'delinquency_count', 'loan_amount',
                        'employment_years']

        # Step 1: Data Split
        eda = model_EDA(output_dir=tmp_output_dir / "EDA")
        train, test = eda.data_split(
            sample_credit_data.copy(), method='stratify', test_size=0.25, strata=[target]
        )
        assert len(train) > 0
        assert len(test) > 0

        # Step 2: Univariate Analysis
        categorical, continuous, var_list = eda.univariate_analysis(
            data=train.copy(), ID=ID, missing_cutoff=50, n_levels=20
        )
        assert len(var_list) > 0

        # Step 3: Feature Selection (PCA)
        fs = feature_selection(output_dir=tmp_output_dir / "Feature Selection")
        selected_vars, pc_weights = fs.pca(
            train[numeric_cols + [target]].copy(), target_id=target, threshold=80
        )
        assert len(selected_vars) > 0

        # Step 4: Feature Transformation
        # Use all numeric cols for model training
        X_train = train[numeric_cols].copy()
        X_test = test[numeric_cols].copy()
        y_train = train[target].copy()
        y_test = test[target].copy()

        trans = Variable_Transformation(
            X_train.copy(), X_test.copy(), transform_var='Standard Scaler',
            output_dir=tmp_output_dir / "Feature Transformation",
        )
        X_test_transformed = trans.variable_transformation()
        assert len(X_test_transformed) > 0

        # Step 5: Model Training (Grid Search)
        mt = model_tuning(output_dir=tmp_output_dir / "Model Tuning")
        param_grid = {
            'n_estimators': [50],
            'max_depth': [3],
            'learning_rate': [0.1],
        }
        results_df, models = mt.grid_search_gbm(X_train, y_train, X_test, y_test, param_grid)
        assert len(models) > 0
        assert results_df['test_AUC_ROC'].iloc[0] > 0.5

        # Step 6: Validation
        val = validation(output_dir=tmp_output_dir / "Validation")
        best_model = models[0]
        train_proba = best_model.predict_proba(X_train)[:, 1]
        test_proba = best_model.predict_proba(X_test)[:, 1]

        # KS
        ks_result = val.calculate_ks(y_train, train_proba, y_test, test_proba)
        assert isinstance(ks_result, pd.DataFrame)

        # PSI
        psi = val.calculate_psi(train_proba, test_proba)
        assert psi >= 0

        # CSI
        csi_result = val.calculate_csi(train[numeric_cols], test[numeric_cols])
        assert isinstance(csi_result, pd.DataFrame)
        assert len(csi_result) > 0

        # Pipeline completed successfully
        assert True
