# End-to-End Sales Forecasting ML Project on GCP

## Project Steps

1. Data Preprocessing: `src/data_preprocessing.py`
2. Model Training & Evaluation: `src/model_training.py`
3. Visualization: `src/visualization.py`
4. GCP Deployment: `src/gcp_deployment.py`

## How to Run

1. Install dependencies:
   ```
   pip install -r requirements.txt
   ```
2. Prepare your sales data as `data/sales.csv` (update script if needed).
3. Run preprocessing:
   ```
   python src/data_preprocessing.py
   ```
4. Train and evaluate models:
   ```
   python src/model_training.py
   ```
5. Visualize results:
   ```
   python src/visualization.py
   ```
6. Deploy to GCP (configure credentials first):
   ```
   python src/gcp_deployment.py
   ```

## Notes

- Update GCP bucket, dataset, and table names in `gcp_deployment.py` as needed.
- Replace placeholder data paths with your actual files.
- For AutoML, enable the API and update the script accordingly.
