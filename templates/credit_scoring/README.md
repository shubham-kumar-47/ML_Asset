# Credit Scoring Pipeline Template

Ready-to-use end-to-end credit scoring model development pipeline using ML Asset Accelerator.

## Quick Start

1. Install the library:
   ```bash
   pip install ml-asset-accelerator[all]
   ```

2. Place your data CSV in the `data/` directory

3. Edit `config.yaml` to match your data schema

4. Run the pipeline:
   ```bash
   python pipeline.py --config config.yaml --data data/your_data.csv
   ```

## Configuration

See `config.yaml` for all available options including:
- Data split method (random, stratified, out-of-time)
- Imputation strategy (mean, median, KNN, MICE)
- Outlier treatment (cap/floor, k-means, z-score)
- Feature selection (PCA, VIF, VarClus-IV)
- WoE transformation settings
- Model hyperparameter grids (GBM, XGBoost, Random Forest)
- MLflow tracking
- Evidently monitoring
- Grafana dashboards

## Output

Results are saved to the `results/` directory:
- `results/EDA/` - Univariate analysis
- `results/Feature Selection/` - PCA, VIF outputs
- `results/Feature Transformation/` - WoE binning
- `results/Model Tuning/` - Grid search results
- `results/Validation/` - CSI, PSI reports
- `results/monitoring/` - Evidently reports (if enabled)
