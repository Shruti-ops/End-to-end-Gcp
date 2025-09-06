# Sales Forecasting Using Machine Learning on Google Cloud

This project demonstrates an end-to-end sales forecasting pipeline using regression models (Linear Regression, Decision Trees) on Google Cloud Platform (GCP). It covers data preprocessing, feature engineering, model training, evaluation, deployment, and visualization.

## Features
- Data preprocessing with Pandas and NumPy
- Regression models: Linear Regression, Decision Trees
- Feature engineering for improved accuracy
- Model evaluation: RMSE, MAE
- Deployment on GCP: BigQuery, AutoML, Cloud Storage
- Visualization with Matplotlib and Seaborn

## Project Structure
- `data/` - Raw and processed datasets
- `notebooks/` - Jupyter notebooks for EDA and prototyping
- `src/` - Source code for data processing, modeling, and deployment
- `models/` - Saved models
- `visualizations/` - Plots and charts

## Setup
1. Clone the repository
2. Create a Python virtual environment
3. Install dependencies: `pip install -r requirements.txt`
4. Configure GCP credentials

## Usage
- Run data preprocessing scripts in `src/`
- Train models and evaluate performance
- Deploy the best model to GCP
- Visualize results in `visualizations/`

## Requirements
- Python 3.8+
- Google Cloud SDK
- pandas, numpy, scikit-learn, matplotlib, seaborn, google-cloud-storage, google-cloud-bigquery

## License
MIT License
