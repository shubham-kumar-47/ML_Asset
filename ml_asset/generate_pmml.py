"""PMML file generation for ML Asset Accelerator."""
from __future__ import annotations

import logging
from pathlib import Path

from sklearn2pmml import sklearn2pmml
from sklearn2pmml.pipeline import PMMLPipeline
from sklearn2pmml.decoration import CategoricalDomain, ContinuousDomain
from sklearn_pandas import DataFrameMapper
from sklearn.preprocessing import LabelBinarizer

from ml_asset.config import MLAssetConfig

logger = logging.getLogger(__name__)


def generate_pmml(
    X_train,
    Y_train,
    model,
    cat_columns: list[str],
    cont_columns: list[str],
    output_file_name: str = "Model",
    output_dir: Path | None = None,
) -> None:
    """Generate a PMML file for the given model.

    Parameters
    ----------
    X_train : DataFrame
        X variables in training dataset.
    Y_train : DataFrame or Series
        Y variable in training dataset.
    model : object
        Model object to be converted into PMML format.
    cat_columns : list
        List of categorical variable names.
    cont_columns : list
        List of numerical/continuous variable names.
    output_file_name : str
        Name of the PMML file to be saved.
    output_dir : Path or None
        Output directory. If None, uses config default.

    Example
    -------
    >>> from ml_asset.generate_pmml import generate_pmml
    >>> generate_pmml(X_train, Y_train, model_object, ["A", "B", "C"], ["D", "E"], "GBM_model")
    """
    if output_dir is None:
        config = MLAssetConfig()
        output_dir = config.output_dir / "PMML Files"

    output_dir.mkdir(parents=True, exist_ok=True)

    try:
        mapper = None
        if len(cat_columns) != 0 and len(cont_columns) != 0:
            mapper = DataFrameMapper(
                [([cat_column], [CategoricalDomain(), LabelBinarizer()]) for cat_column in cat_columns]
                + [(cont_columns, ContinuousDomain())]
            )
        elif len(cat_columns) != 0:
            mapper = DataFrameMapper(
                [([cat_column], [CategoricalDomain(), LabelBinarizer()]) for cat_column in cat_columns]
            )

        classifier = model

        if mapper is not None:
            pipeline = PMMLPipeline([("mapper", mapper), ("classifier", classifier)])
        else:
            pipeline = PMMLPipeline([("classifier", classifier)])

        pipeline.fit(X_train, Y_train)

        output_path = output_dir / f"{output_file_name}.pmml"
        sklearn2pmml(pipeline, str(output_path), with_repr=True)
        logger.info("PMML file saved to %s", output_path)

    except Exception as e:
        logger.error("Error generating PMML: %s", e)
        raise
