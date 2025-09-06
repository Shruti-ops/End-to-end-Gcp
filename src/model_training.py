import joblib
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error
import pandas as pd
import os

# Model training and evaluation script

def train_linear_regression(X_train, y_train):
    model = LinearRegression()
    model.fit(X_train, y_train)
    return model

def train_decision_tree(X_train, y_train):
    model = DecisionTreeRegressor(random_state=42)
    model.fit(X_train, y_train)
    return model

def evaluate_model(model, X_test, y_test):
    preds = model.predict(X_test)
    # For older scikit-learn, compute RMSE manually
    mse = mean_squared_error(y_test, preds)
    rmse = mse ** 0.5
    mae = mean_absolute_error(y_test, preds)
    return rmse, mae

if __name__ == "__main__":
    # Load processed data with correct path
    processed_path = os.path.join(os.path.dirname(__file__), '..', 'data', 'processed_sales.csv')
    data = pd.read_csv(processed_path)
    # Encode categorical features
    X = data.drop('sales', axis=1)
    y = data['sales']
    X = pd.get_dummies(X, columns=[col for col in X.columns if X[col].dtype == 'object'])
    split = int(0.8 * len(data))
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    lr_model = train_linear_regression(X_train, y_train)
    dt_model = train_decision_tree(X_train, y_train)

    lr_rmse, lr_mae = evaluate_model(lr_model, X_test, y_test)
    dt_rmse, dt_mae = evaluate_model(dt_model, X_test, y_test)

    print(f"Linear Regression - RMSE: {lr_rmse}, MAE: {lr_mae}")
    print(f"Decision Tree - RMSE: {dt_rmse}, MAE: {dt_mae}")

    # Save models
    joblib.dump(lr_model, os.path.join(os.path.dirname(__file__), '..', 'models', 'linear_regression.joblib'))
    joblib.dump(dt_model, os.path.join(os.path.dirname(__file__), '..', 'models', 'decision_tree.joblib'))

    # Save test set and predictions for visualization
    y_pred = lr_model.predict(X_test)
    y_test.to_csv(os.path.join(os.path.dirname(__file__), '..', 'data', 'y_test.csv'), index=False)
    pd.DataFrame({'y_pred': y_pred}).to_csv(os.path.join(os.path.dirname(__file__), '..', 'data', 'y_pred.csv'), index=False)
