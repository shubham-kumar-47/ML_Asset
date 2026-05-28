"""ML Asset Accelerator - Credit Scoring Model Development Framework."""
__version__ = "0.1.0"

from ml_asset.config import MLAssetConfig
from ml_asset.excel_formatting import ExcelFormatter
from ml_asset.eda import ModelEDA
from ml_asset.feature_selection import FeatureSelection
from ml_asset.feature_transformation import (
    VariableTransformation,
    Encoding,
    PercentileBinning,
    WoEBinningAutomated,
    WoETransformation,
    WoETransformationManual,
)
from ml_asset.model_tuning import ModelTuning
from ml_asset.validation import Validation
from ml_asset.model_interpretability import ReasonCode
from ml_asset.y_variable import YVariable

# Backwards compatibility aliases
model_EDA = ModelEDA
feature_selection = FeatureSelection
model_tuning = ModelTuning
validation = Validation
excel_formatting = ExcelFormatter
