# Support-Vector-Regression-SVR-Implementation

Overview
Support Vector Regression (SVR) is a supervised learning algorithm used for regression analysis. It works by finding a function that approximates the relationship between input features and continuous target values while maintaining all the main features that characterize Support Vector Machines (SVMs).

Features
Data generation and preprocessing

SVR model training with different kernel functions

Model evaluation and visualization

Comparison of different kernel performances

Hyperparameter tuning demonstration

Requirements
Python 3.6+

scikit-learn

NumPy

Matplotlib

Pandas

Installation
Clone this repository:

bash
git clone <repository-url>
cd svr-implementation
Install required packages:

bash
pip install scikit-learn numpy matplotlib pandas
Usage
The main script demonstrates:

Data Generation: Creates a synthetic dataset with non-linear patterns

Data Preprocessing: Standardizes features using StandardScaler

Model Training: Trains SVR models with different kernels (Linear, RBF, Polynomial)

Evaluation: Calculates performance metrics (MSE, R² Score)

Visualization: Plots actual vs predicted values and decision boundaries

Basic Example
python
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score

# Preprocess data
scaler_X = StandardScaler()
scaler_y = StandardScaler()
X_scaled = scaler_X.fit_transform(X)
y_scaled = scaler_y.fit_transform(y.reshape(-1, 1)).ravel()

# Train SVR model
svr_rbf = SVR(kernel='rbf', C=100, gamma=0.1, epsilon=0.1)
svr_rbf.fit(X_scaled, y_scaled)

# Make predictions
y_pred_scaled = svr_rbf.predict(X_scaled)
y_pred = scaler_y.inverse_transform(y_pred_scaled.reshape(-1, 1)).ravel()
Model Parameters
C: Regularization parameter (controls trade-off between achieving low training error and low testing error)

kernel: Type of kernel function ('linear', 'rbf', 'poly', 'sigmoid')

gamma: Kernel coefficient for 'rbf', 'poly', and 'sigmoid'

epsilon: Epsilon-tube within which no penalty is associated in the training loss function

Results
The implementation includes performance evaluation using:

Mean Squared Error (MSE)

R-squared (R²) Score

Visual comparison of actual vs predicted values
