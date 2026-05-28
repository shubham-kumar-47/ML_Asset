"""Model Tuning module for ML Asset Accelerator.

This module performs ML model tuning:
- Hyperparameter tuning via grid search (Random Forest, GBM, XGBoost)
- Recursive Feature Elimination
- Cross Validation
"""
from __future__ import annotations

import logging
import os
import re
import warnings
from collections import OrderedDict
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn.metrics as metrics
from openpyxl.drawing.image import Image
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_selection import RFECV
from sklearn.model_selection import KFold, ParameterGrid, StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import SVC
from xgboost import XGBClassifier

from ml_asset.config import MLAssetConfig
from ml_asset.excel_formatting import ExcelFormatter as ef
from ml_asset.validation import Validation as mv

logger = logging.getLogger(__name__)
warnings.filterwarnings("ignore")


class ModelTuning:
    """Model tuning for hyperparameter optimization and feature selection.

    Supports Random Forest, GBM, and XGBoost classifiers.

    Example
    -------
    >>> from ml_asset.model_tuning import ModelTuning
    >>> mt = ModelTuning()
    >>> results, models = mt.grid_search_gbm(x_train, y_train, x_test, y_test, param_grid)
    """

    # Styles - openpyxl
    __format_table_header = ef.formatting_openpyxl(format_name='table_header')
    __format_table_title = ef.formatting_openpyxl(format_name='table_title')
    __format_table_cells = ef.formatting_openpyxl(format_name='table_cells')
    __format_cell_highlight1 = ef.formatting_openpyxl(format_name='cell_highlight1')

    def __init__(self, output_dir: Path | None = None) -> None:
        """Initialize ModelTuning.

        Parameters
        ----------
        output_dir : Path or None
            Output directory. If None, uses config default.
        """
        if output_dir is None:
            config = MLAssetConfig()
            output_dir = config.output_dir / "Model Tuning"
        self._save_directory = output_dir
        self._save_directory.mkdir(parents=True, exist_ok=True)

    @classmethod
    def ensure_directories(cls, output_dir: Path | None = None) -> Path:
        """Create output directories if they don't exist."""
        if output_dir is None:
            config = MLAssetConfig()
            output_dir = config.output_dir / "Model Tuning"
        output_dir.mkdir(parents=True, exist_ok=True)
        return output_dir

    @classmethod
    def __find_optimal_cutoff(cls, y_actual: np.ndarray, y_predicted_proba: np.ndarray) -> float:
        """Find optimal probability cutoff using Youden's J statistic.

        Parameters
        ----------
        y_actual : array-like
            Actual target values.
        y_predicted_proba : array-like
            Predicted probabilities.

        Returns
        -------
        float
            Optimal threshold value.
        """
        fpr, tpr, thresholds = metrics.roc_curve(y_actual, y_predicted_proba)
        j_scores = tpr - fpr
        optimal_idx = np.argmax(j_scores)
        return thresholds[optimal_idx]

    def _calculate_metrics(
        self,
        model,
        x_train: pd.DataFrame,
        y_train: pd.Series,
        x_test: pd.DataFrame,
        y_test: pd.Series,
        threshold: float | None = None,
    ) -> dict:
        """Calculate comprehensive model metrics.

        Returns
        -------
        dict
            Dictionary with train/test metrics.
        """
        train_proba = model.predict_proba(x_train)[:, 1]
        test_proba = model.predict_proba(x_test)[:, 1]

        if threshold is None:
            threshold = self.__find_optimal_cutoff(y_train, train_proba)

        train_pred = (train_proba >= threshold).astype(int)
        test_pred = (test_proba >= threshold).astype(int)

        # AUC-ROC
        train_auc = metrics.roc_auc_score(y_train, train_proba)
        test_auc = metrics.roc_auc_score(y_test, test_proba)

        # KS
        train_ks = self._calculate_ks_stat(y_train, train_proba)
        test_ks = self._calculate_ks_stat(y_test, test_proba)

        # GINI
        train_gini = 2 * train_auc - 1
        test_gini = 2 * test_auc - 1

        # Accuracy, Precision, Recall, F1
        train_accuracy = metrics.accuracy_score(y_train, train_pred)
        test_accuracy = metrics.accuracy_score(y_test, test_pred)
        train_precision = metrics.precision_score(y_train, train_pred, zero_division=0)
        test_precision = metrics.precision_score(y_test, test_pred, zero_division=0)
        train_recall = metrics.recall_score(y_train, train_pred, zero_division=0)
        test_recall = metrics.recall_score(y_test, test_pred, zero_division=0)
        train_f1 = metrics.f1_score(y_train, train_pred, zero_division=0)
        test_f1 = metrics.f1_score(y_test, test_pred, zero_division=0)

        # Decile captures
        train_captures = self._decile_captures(y_train, train_proba)
        test_captures = self._decile_captures(y_test, test_proba)

        return {
            'y_probability_threshold': threshold,
            'train_AUC_ROC': round(train_auc, 4),
            'test_AUC_ROC': round(test_auc, 4),
            'train_Gini_index': round(train_gini, 4),
            'test_Gini_index': round(test_gini, 4),
            'train_MaxKS': round(train_ks, 4),
            'test_MaxKS': round(test_ks, 4),
            'train_Accuracy': round(train_accuracy, 4),
            'test_Accuracy': round(test_accuracy, 4),
            'train_Precision': round(train_precision, 4),
            'test_Precision': round(test_precision, 4),
            'train_Recall': round(train_recall, 4),
            'test_Recall': round(test_recall, 4),
            'train_F1_score': round(train_f1, 4),
            'test_F1_score': round(test_f1, 4),
            'train_Capture_Decile1': round(train_captures[0], 4),
            'test_Capture_Decile1': round(test_captures[0], 4),
            'train_Capture_Decile2': round(train_captures[1], 4),
            'test_Capture_Decile2': round(test_captures[1], 4),
            'train_Capture_Decile3': round(train_captures[2], 4),
            'test_Capture_Decile3': round(test_captures[2], 4),
        }

    def _calculate_ks_stat(self, y_true: pd.Series | np.ndarray, y_proba: np.ndarray) -> float:
        """Calculate KS statistic."""
        fpr, tpr, _ = metrics.roc_curve(y_true, y_proba)
        return max(tpr - fpr)

    def _decile_captures(self, y_true: pd.Series | np.ndarray, y_proba: np.ndarray) -> list[float]:
        """Calculate decile captures (top 3 deciles).

        Returns
        -------
        list
            Capture rates for decile 1, 2, 3.
        """
        df = pd.DataFrame({'actual': y_true, 'proba': y_proba})
        df = df.sort_values('proba', ascending=False).reset_index(drop=True)
        total_events = df['actual'].sum()
        if total_events == 0:
            return [0.0, 0.0, 0.0]

        decile_size = len(df) // 10
        captures = []
        cumulative = 0
        for i in range(3):
            start = i * decile_size
            end = (i + 1) * decile_size
            decile_events = df['actual'].iloc[start:end].sum()
            cumulative += decile_events
            captures.append(cumulative / total_events)
        return captures

    def grid_search_gbm(
        self,
        x_train: pd.DataFrame,
        y_train: pd.Series,
        x_test: pd.DataFrame,
        y_test: pd.Series,
        param_grid: dict,
    ) -> tuple[pd.DataFrame, list]:
        """Perform grid search for Gradient Boosting Machine.

        Parameters
        ----------
        x_train : DataFrame
            Training features.
        y_train : Series
            Training target.
        x_test : DataFrame
            Test features.
        y_test : Series
            Test target.
        param_grid : dict
            Parameter grid for search.

        Returns
        -------
        tuple of (DataFrame, list)
            Results dataframe and list of trained models.
        """
        results = []
        models = []
        param_list = list(ParameterGrid(param_grid))

        for i, params in enumerate(param_list):
            logger.info("GBM Grid Search: %d/%d", i + 1, len(param_list))
            model = GradientBoostingClassifier(**params, random_state=42)
            model.fit(x_train, y_train)
            model_metrics = self._calculate_metrics(model, x_train, y_train, x_test, y_test)
            model_metrics.update(params)
            results.append(model_metrics)
            models.append(model)

        results_df = pd.DataFrame(results)
        logger.info("GBM Grid Search complete. %d combinations evaluated.", len(param_list))
        return results_df, models

    def grid_search_xgboost(
        self,
        x_train: pd.DataFrame,
        y_train: pd.Series,
        x_test: pd.DataFrame,
        y_test: pd.Series,
        param_grid: dict,
    ) -> tuple[pd.DataFrame, list]:
        """Perform grid search for XGBoost.

        Parameters
        ----------
        x_train : DataFrame
            Training features.
        y_train : Series
            Training target.
        x_test : DataFrame
            Test features.
        y_test : Series
            Test target.
        param_grid : dict
            Parameter grid for search.

        Returns
        -------
        tuple of (DataFrame, list)
            Results dataframe and list of trained models.
        """
        results = []
        models = []
        param_list = list(ParameterGrid(param_grid))

        for i, params in enumerate(param_list):
            logger.info("XGBoost Grid Search: %d/%d", i + 1, len(param_list))
            model = XGBClassifier(**params, random_state=42, use_label_encoder=False, eval_metric='logloss')
            model.fit(x_train, y_train)
            model_metrics = self._calculate_metrics(model, x_train, y_train, x_test, y_test)
            model_metrics.update(params)
            results.append(model_metrics)
            models.append(model)

        results_df = pd.DataFrame(results)
        logger.info("XGBoost Grid Search complete. %d combinations evaluated.", len(param_list))
        return results_df, models

    def grid_search_random_forest(
        self,
        x_train: pd.DataFrame,
        y_train: pd.Series,
        x_test: pd.DataFrame,
        y_test: pd.Series,
        param_grid: dict,
    ) -> tuple[pd.DataFrame, list]:
        """Perform grid search for Random Forest.

        Parameters
        ----------
        x_train : DataFrame
            Training features.
        y_train : Series
            Training target.
        x_test : DataFrame
            Test features.
        y_test : Series
            Test target.
        param_grid : dict
            Parameter grid for search.

        Returns
        -------
        tuple of (DataFrame, list)
            Results dataframe and list of trained models.
        """
        results = []
        models = []
        param_list = list(ParameterGrid(param_grid))

        for i, params in enumerate(param_list):
            logger.info("Random Forest Grid Search: %d/%d", i + 1, len(param_list))
            model = RandomForestClassifier(**params, random_state=42)
            model.fit(x_train, y_train)
            model_metrics = self._calculate_metrics(model, x_train, y_train, x_test, y_test)
            model_metrics.update(params)
            results.append(model_metrics)
            models.append(model)

        results_df = pd.DataFrame(results)
        logger.info("Random Forest Grid Search complete. %d combinations evaluated.", len(param_list))
        return results_df, models

    def recursive_feature_elimination(
        self,
        x_train: pd.DataFrame,
        y_train: pd.Series,
        x_test: pd.DataFrame,
        y_test: pd.Series,
        model_object,
        scoring: str = 'f1',
        cv: int = 5,
    ) -> tuple[pd.DataFrame, list[str], object]:
        """Perform recursive feature elimination.

        Parameters
        ----------
        x_train : DataFrame
            Training features.
        y_train : Series
            Training target.
        x_test : DataFrame
            Test features.
        y_test : Series
            Test target.
        model_object : estimator
            Model to use for RFE.
        scoring : str
            Scoring metric for optimization.
        cv : int
            Number of cross-validation folds.

        Returns
        -------
        tuple of (DataFrame, list, object)
            Results dataframe, selected column names, trained model.
        """
        rfecv = RFECV(estimator=model_object, step=1, cv=cv, scoring=scoring)
        rfecv.fit(x_train, y_train)

        selected_columns = x_train.columns[rfecv.support_].tolist()

        # Retrain model on selected features
        model_object.fit(x_train[selected_columns], y_train)
        model_metrics = self._calculate_metrics(
            model_object, x_train[selected_columns], y_train, x_test[selected_columns], y_test
        )

        results = pd.DataFrame([model_metrics])
        results['n_features'] = len(selected_columns)
        results['selected_features'] = str(selected_columns)

        logger.info(
            "RFE complete. Selected %d/%d features.", len(selected_columns), len(x_train.columns)
        )
        return results, selected_columns, model_object

    def recursive_feature_elimination_ks(
        self,
        x_train: pd.DataFrame,
        y_train: pd.Series,
        x_test: pd.DataFrame,
        y_test: pd.Series,
        model_object,
    ) -> tuple[pd.DataFrame, list[str], object]:
        """Perform recursive feature elimination optimizing KS statistic.

        Removes one variable at a time (least important) and selects the
        feature set with highest test KS.

        Parameters
        ----------
        x_train : DataFrame
            Training features.
        y_train : Series
            Training target.
        x_test : DataFrame
            Test features.
        y_test : Series
            Test target.
        model_object : estimator
            Model to use (must have feature_importances_).

        Returns
        -------
        tuple of (DataFrame, list, object)
            Results dataframe, selected column names, trained model.
        """
        current_cols = list(x_train.columns)
        results_list = []

        while len(current_cols) > 1:
            model_object.fit(x_train[current_cols], y_train)
            model_metrics = self._calculate_metrics(
                model_object, x_train[current_cols], y_train, x_test[current_cols], y_test
            )

            # Get feature importances
            importances = model_object.feature_importances_
            importance_df = pd.DataFrame({
                'feature': current_cols,
                'importance': importances,
            }).sort_values('importance')

            # Remove least important feature
            removed_feature = importance_df.iloc[0]['feature']
            model_metrics['removed_column'] = removed_feature
            model_metrics['n_features'] = len(current_cols)
            results_list.append(model_metrics)

            current_cols.remove(removed_feature)

        results_df = pd.DataFrame(results_list)

        # Select the feature set with best test KS
        best_idx = results_df['test_MaxKS'].idxmax()
        best_n_features = int(results_df.loc[best_idx, 'n_features'])
        selected_columns = list(x_train.columns)
        # Remove features up to the best iteration
        for i in range(best_idx):
            removed = results_df.loc[i, 'removed_column']
            selected_columns.remove(removed)

        # Retrain on best features
        model_object.fit(x_train[selected_columns], y_train)

        logger.info("RFE-KS complete. Selected %d features.", len(selected_columns))
        return results_df, selected_columns, model_object

    def cross_validation(
        self,
        x_data: pd.DataFrame,
        y_data: pd.Series,
        model_object,
        kfolds: list[int] | None = None,
        stratified: bool = True,
    ) -> pd.DataFrame:
        """Perform k-fold cross validation.

        Parameters
        ----------
        x_data : DataFrame
            Feature data.
        y_data : Series
            Target data.
        model_object : estimator
            Model to evaluate.
        kfolds : list or None
            List of k values for k-fold CV.
        stratified : bool
            Whether to use stratified k-fold.

        Returns
        -------
        DataFrame
            Cross-validation results for each fold configuration.
        """
        if kfolds is None:
            kfolds = [5, 10]

        all_results = []

        for k in kfolds:
            if stratified:
                kf = StratifiedKFold(n_splits=k, shuffle=True, random_state=42)
            else:
                kf = KFold(n_splits=k, shuffle=True, random_state=42)

            fold_metrics = []
            for fold_idx, (train_idx, test_idx) in enumerate(kf.split(x_data, y_data)):
                x_train_fold = x_data.iloc[train_idx]
                y_train_fold = y_data.iloc[train_idx]
                x_test_fold = x_data.iloc[test_idx]
                y_test_fold = y_data.iloc[test_idx]

                model_object.fit(x_train_fold, y_train_fold)
                fold_result = self._calculate_metrics(
                    model_object, x_train_fold, y_train_fold, x_test_fold, y_test_fold
                )
                fold_result['kfold'] = k
                fold_result['fold_num'] = fold_idx + 1
                fold_metrics.append(fold_result)

            all_results.extend(fold_metrics)

        results_df = pd.DataFrame(all_results)
        logger.info("Cross-validation complete for k=%s", kfolds)
        return results_df
