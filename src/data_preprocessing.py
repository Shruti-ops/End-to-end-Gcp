import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

# Data loading and preprocessing script

def load_data(filepath):
    """Load sales data from CSV."""
    return pd.read_csv(filepath)

def preprocess_data(df):
    """Basic preprocessing: handle missing values, feature engineering, etc."""
    df = df.dropna()
    # Example feature engineering: extract month from date
    if 'date' in df.columns:
        df['month'] = pd.to_datetime(df['date']).dt.month
    return df

def split_data(df, target_column):
    X = df.drop(target_column, axis=1)
    y = df[target_column]
    return train_test_split(X, y, test_size=0.2, random_state=42)

if __name__ == "__main__":
    data_path = os.path.join(os.path.dirname(__file__), '..', 'data', 'sales.csv')
    df = load_data(data_path)
    df = preprocess_data(df)
    # Save processed data for model training
    processed_path = os.path.join(os.path.dirname(__file__), '..', 'data', 'processed_sales.csv')
    df.to_csv(processed_path, index=False)
    X_train, X_test, y_train, y_test = split_data(df, target_column='sales')
    print(f"Train shape: {X_train.shape}, Test shape: {X_test.shape}")
