# ML Asset Accelerator

A comprehensive **Credit Scoring Model Development Framework** that streamlines the end-to-end process of building, validating, and deploying credit scoring models.

## Overview

ML Asset Accelerator is a Python-based framework designed to accelerate machine learning model development workflows, with special focus on credit scoring and financial risk assessment. It provides modular components for data preparation, feature engineering, model building, validation, and interpretability.

## Key Features

- **End-to-End Model Development Pipeline**: From data ingestion to model deployment
- **EDA & Data Quality**: Comprehensive exploratory data analysis and preprocessing modules
- **Advanced Feature Engineering**: 
  - Automated WOE (Weight of Evidence) binning and transformation
  - Variable clustering and IV (Information Value) analysis
  - PCA-based variable reduction
  - VIF calculation for multicollinearity detection
- **Model Development**:
  - GridSearch hyperparameter tuning for GBM models
  - Recursive Feature Elimination (RFE) for feature selection
  - Cross-validation and model evaluation
- **Model Validation**:
  - CSI (Characteristic Stability Index) analysis
  - PSI (Population Stability Index) monitoring
  - KS (Kolmogorov-Smirnov) statistics
- **Model Interpretability**:
  - Feature importance analysis
  - Reason codes generation
  - VWOE (Variable WOE) based interpretation
  - Similarity scoring for model predictions
- **PMML Export**: Generate PMML files for model portability and deployment
- **Monitoring Integration**: 
  - MLflow tracking for experiment management
  - Evidently integration for model monitoring
  - Prometheus metrics and Grafana dashboards
- **MCP Server**: Model Control Platform support for enterprise integration

## Installation

### Prerequisites

- Python 3.9 or higher
- pip or conda package manager

### Basic Installation

```bash
pip install ml-asset-accelerator
```

### With Optional Dependencies

```bash
# With MLOps features (MLflow, AWS S3)
pip install ml-asset-accelerator[mlops]

# With monitoring features (Evidently, Prometheus, Grafana)
pip install ml-asset-accelerator[monitoring]

# With MCP server support
pip install ml-asset-accelerator[mcp]

# With all optional dependencies
pip install ml-asset-accelerator[all]

# Development dependencies (testing, linting, documentation)
pip install ml-asset-accelerator[dev]
```

### From Source

```bash
git clone <repository-url>
cd ML_Asset
pip install -e .

# Install with all dependencies
pip install -e ".[all]"
```

## Quick Start

### Basic Usage

```python
import pandas as pd
from ml_asset.eda import ModelEDA
from ml_asset.feature_selection import FeatureSelection
from ml_asset.feature_transformation import WoETransformation
from ml_asset.model_tuning import ModelTuning
from ml_asset.validation import Validation

# Load your data
data = pd.read_csv('your_data.csv')
target = 'target_variable'

# Initialize EDA module
eda = ModelEDA()

# Split data
train, test = eda.data_split(data, method='stratify', test_size=0.25, strata=[target])

# Univariate analysis
categorical, continuous, var_list = ModelEDA.univariate_analysis(
    data=train, 
    ID='id_column',
    missing_cutoff=10,
    n_levels=20
)

# Feature selection
fs = FeatureSelection()
selected_vars, weights = fs.pca(train, target, threshold=40)

# WOE transformation
woe = WoETransformation(transformation_type='Automated', v_type='c')
train_transformed = woe.woe_transformation(train[selected_vars + [target]], target=target)

# Model tuning
tuning = ModelTuning()
out_df, models = tuning.grid_search_gbm(
    train_transformed, test_transformed,
    train_y, test_y,
    learning_rate=[0.01, 0.1],
    n_estimators=[100, 200, 300]
)

# Validation
validator = Validation()
psi_score, psi_values = validator.calculate_psi(train_probs, test_probs)
csi_check = validator.calculate_csi(train_data, test_data, selected_vars)
```

### Command Line Interface

```bash
# Display available commands
ml-asset-cli --help

# Run model development pipeline
ml-asset-cli develop --config config.yaml
```

### MCP Server

```bash
# Start ML Asset MCP server
ml-asset-mcp --host 0.0.0.0 --port 8080
```

## Project Structure

```
ML_Asset/
├── ml_asset/                          # Main package
│   ├── __init__.py
│   ├── cli.py                         # Command-line interface
│   ├── config.py                      # Configuration management
│   ├── utils.py                       # Utility functions
│   ├── eda.py                         # Exploratory Data Analysis
│   ├── feature_selection.py           # Feature selection algorithms
│   ├── feature_transformation.py      # Feature engineering & WOE
│   ├── model_tuning.py               # Model optimization & tuning
│   ├── validation.py                  # Model validation metrics
│   ├── model_interpretability.py     # Model explanation & reasoning
│   ├── y_variable.py                 # Target variable analysis
│   ├── generate_pmml.py              # PMML export
│   ├── excel_formatting.py           # Output formatting
│   ├── mcp/                          # MCP server components
│   │   ├── server.py                 # MCP server
│   │   ├── tools.py                  # MCP tools
│   │   ├── resources.py              # MCP resources
│   │   └── prompts.py                # MCP prompts
│   └── integrations/                 # Third-party integrations
│       ├── mlflow_tracker.py         # MLflow integration
│       ├── evidently_monitor.py      # Model monitoring
│       └── grafana_dashboard.py      # Grafana integration
├── src/                               # Legacy/example modules
├── templates/                         # MCP templates
├── tests/                             # Test suite
├── monitoring/                        # Monitoring configurations
├── pyproject.toml                     # Project metadata & dependencies
├── requirements.txt                   # Core dependencies
├── requirements-dev.txt               # Development dependencies
├── Dockerfile                         # Container configuration
├── docker-compose.yml                 # Docker compose setup
├── Taskfile.yml                       # Task automation
├── mcp-config.json                    # MCP configuration
└── MANIFEST.in                        # Package manifest
```

## Core Modules

### EDA (Exploratory Data Analysis)
- Data splitting (random, stratified)
- Univariate analysis for feature profiling
- Missing value imputation (mean, median, MICE, KNN)
- Outlier detection and treatment (capping, k-means, z-score)

### Feature Selection
- PCA (Principal Component Analysis)
- VIF (Variance Inflation Factor) calculation
- Variable clustering with IV (Information Value)
- Correlation analysis

### Feature Transformation
- WOE (Weight of Evidence) binning:
  - Automated binning
  - Optimized binning with monotonicity constraints
  - Manual binning from specifications
- Variable encoding
- Percentile-based binning
- WOE transformation for categorical and continuous variables

### Model Tuning
- GridSearch for hyperparameter optimization
- Gradient Boosting Machines (GBM)
- Recursive Feature Elimination (RFE)
- Cross-validation with KS score cutoff

### Validation
- CSI (Characteristic Stability Index)
- PSI (Population Stability Index)
- KS (Kolmogorov-Smirnov) statistic
- Model performance metrics

### Model Interpretability
- Feature importance analysis
- VWOE (Variable WOE) generation
- Reason codes for predictions
- Top variable distribution analysis
- Similarity scoring

## Dependencies

### Core Dependencies
- **pandas** (≥1.5): Data manipulation and analysis
- **numpy** (≥1.21): Numerical computations
- **scikit-learn** (≥1.2): Machine learning algorithms
- **scipy** (≥1.9): Scientific computing
- **xgboost** (≥1.7): Gradient boosting models
- **openpyxl** & **xlsxwriter**: Excel file handling
- **impyute**: Advanced imputation methods
- **sklearn-pandas**: Scikit-learn integration
- **sklearn2pmml**: PMML export

### Optional Dependencies

**MLOps**:
- mlflow (≥2.8): Experiment tracking
- boto3: AWS integration

**Monitoring**:
- evidently (≥0.4): Model monitoring
- prometheus-client (≥0.19): Prometheus metrics
- grafana-api: Grafana integration

**MCP Server**:
- mcp (≥1.0): Model Control Platform
- fastapi: Web framework
- uvicorn: ASGI server
- pydantic (≥2.0): Data validation

**Development**:
- pytest (≥7.0): Testing framework
- pytest-cov: Code coverage
- ruff: Python linter
- black: Code formatter
- mypy: Type checking
- pdoc3: Documentation generation

## Configuration

Configure ML Asset through environment variables or configuration files:

```yaml
# config.yaml
model:
  target_variable: "target"
  id_column: "id"
  test_size: 0.25
  
preprocessing:
  missing_cutoff: 10
  n_levels: 20
  outlier_method: "cap_floor"
  
feature_selection:
  pca_threshold: 40
  vif_threshold: 10
  
modeling:
  algorithm: "gbm"
  learning_rate: [0.01, 0.1]
  n_estimators: [100, 200, 300]
```

## Docker Support

### Build Image

```bash
docker build -t ml-asset-accelerator .
```

### Run Container

```bash
docker run -p 8080:8080 -e ML_ASSET_OUTPUT_DIR=/results ml-asset-accelerator
```

### Using Docker Compose

```bash
docker-compose up -d
```

## Testing

```bash
# Run all tests
pytest

# Run with coverage
pytest --cov=ml_asset

# Run specific test file
pytest tests/test_eda.py

# Run with verbose output
pytest -v
```

## Code Quality

```bash
# Format code with black
black ml_asset/

# Lint with ruff
ruff check ml_asset/

# Type checking with mypy
mypy ml_asset/

# Run all checks
black ml_asset/ && ruff check ml_asset/ && mypy ml_asset/
```

## Generate Documentation

```bash
# Generate HTML documentation
pdoc3 --html ml_asset --output-dir docs/
```

## Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/your-feature`)
3. Make your changes and add tests
4. Run code quality checks
5. Commit with clear messages
6. Push to your fork
7. Open a pull request

## Examples

See the `main.py` file for a complete end-to-end example of the model development workflow, including:
- Target variable analysis (roll rates, vintage analysis)
- Data preprocessing and imputation
- Univariate and multivariate analysis
- Feature selection using PCA and VIF
- WOE transformation (automated, optimized, and manual)
- GridSearch model tuning
- Recursive feature elimination
- Model validation (CSI, PSI)
- Model interpretability analysis
- PMML export

## Architecture

ML Asset follows a modular architecture with clear separation of concerns:

- **Data Pipeline**: EDA → Feature Selection → Feature Transformation
- **Modeling Pipeline**: Data Preparation → Hyperparameter Tuning → Model Selection
- **Validation Pipeline**: Model Evaluation → Stability Analysis → Performance Monitoring
- **Deployment Pipeline**: PMML Export → MCP Integration → Production Serving

## Performance Considerations

- Use stratified sampling for imbalanced datasets
- Apply appropriate feature scaling for tree-based models
- Monitor PSI and CSI for model drift detection
- Use cross-validation to assess model generalization
- Consider feature importance and business interpretability

## Troubleshooting

### Installation Issues
- Ensure Python version ≥3.9
- Use virtual environment: `python -m venv venv && source venv/bin/activate`
- Update pip: `pip install --upgrade pip`

### Memory Issues
- Reduce dataset size for initial testing
- Use `test_size` parameter in data splitting
- Process data in chunks for large datasets

### Model Performance
- Check data quality and missing values
- Verify feature engineering steps
- Review feature selection thresholds
- Validate hyperparameter ranges

## License

MIT License - See LICENSE file for details

## Support

For issues, questions, or suggestions:
- Open an issue on GitHub
- Check existing documentation
- Review the example scripts

## Citation

If you use ML Asset Accelerator in your research or projects, please cite:

```bibtex
@software{ml_asset_accelerator,
  title={ML Asset Accelerator: Credit Scoring Model Development Framework},
  author={ML Asset Team},
  version={0.1.0},
  year={2024}
}
```

---

**Version**: 0.1.0  
**Status**: Alpha (Active Development)  
**Python**: 3.9+  
**Last Updated**: 2024
