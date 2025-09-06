import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import os

# Visualization script

def plot_predictions(y_true, y_pred, model_name, save_path):
    plt.figure(figsize=(8, 5))
    sns.scatterplot(x=y_true, y=y_pred)
    plt.xlabel('Actual Sales')
    plt.ylabel('Predicted Sales')
    plt.title(f'{model_name} Predictions')
    plt.plot([y_true.min(), y_true.max()], [y_true.min(), y_true.max()], 'r--')
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

if __name__ == "__main__":
    # Example usage: load test data and predictions
    base_dir = os.path.dirname(__file__)
    y_true = pd.read_csv(os.path.join(base_dir, '..', 'data', 'y_test.csv')).values.flatten()
    y_pred = pd.read_csv(os.path.join(base_dir, '..', 'data', 'y_pred.csv'))['y_pred'].values.flatten()
    plot_predictions(y_true, y_pred, 'Linear Regression', os.path.join(base_dir, '..', 'visualizations', 'lr_predictions.png'))
