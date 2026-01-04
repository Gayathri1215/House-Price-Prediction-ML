# ==========================================
# HOUSE PRICE PREDICTION – ML MINI PROJECT
# WITH GRAPH OUTPUT (VS CODE)
# ==========================================

# 1. IMPORT LIBRARIES
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib

# ------------------------------------------
# 2. LOAD DATASET
# ------------------------------------------
data = pd.read_csv("dataset.csv")
print("Dataset Loaded Successfully\n")
print(data.head())

# ------------------------------------------
# 3. DATA EXPLORATION
# ------------------------------------------
print("\nDataset Info:")
print(data.info())

print("\nStatistical Summary:")
print(data.describe())

# ------------------------------------------
# 4. FEATURE & TARGET SELECTION
# ------------------------------------------
X = data[['Area', 'Bedrooms', 'Bathrooms']]
y = data['Price']

# ------------------------------------------
# 5. TRAIN-TEST SPLIT
# ------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ------------------------------------------
# 6. FEATURE SCALING
# ------------------------------------------
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ------------------------------------------
# 7. MODEL TRAINING
# ------------------------------------------
model = LinearRegression()
model.fit(X_train_scaled, y_train)

print("\nModel Training Completed")

# ------------------------------------------
# 8. MODEL EVALUATION
# ------------------------------------------
y_pred = model.predict(X_test_scaled)

mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("\nModel Evaluation Results:")
print("MAE :", mae)
print("MSE :", mse)
print("RMSE:", rmse)
print("R2  :", r2)

# ==========================================
# 9. GRAPH OUTPUT
# ==========================================

# GRAPH 1: Actual vs Predicted Price
plt.figure()
plt.scatter(y_test, y_pred)
plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.title("Actual Price vs Predicted Price")
plt.show()

# GRAPH 2: Area vs Price
plt.figure()
plt.scatter(data['Area'], data['Price'])
plt.xlabel("Area (sq ft)")
plt.ylabel("House Price")
plt.title("Area vs House Price")
plt.show()

# GRAPH 3: Residual Plot
residuals = y_test - y_pred
plt.figure()
plt.scatter(y_pred, residuals)
plt.xlabel("Predicted Price")
plt.ylabel("Residuals")
plt.title("Residual Plot")
plt.axhline(0)
plt.show()

# ------------------------------------------
# 10. NEW HOUSE PRICE PREDICTION
# ------------------------------------------
new_house = np.array([[1400, 3, 2]])  # Area, Bedrooms, Bathrooms
new_house_scaled = scaler.transform(new_house)
predicted_price = model.predict(new_house_scaled)

print("\nPredicted House Price:", predicted_price[0])

# ------------------------------------------
# 11. SAVE MODEL
# ------------------------------------------
joblib.dump(model, "house_price_model.pkl")
joblib.dump(scaler, "scaler.pkl")

print("\nModel and Scaler Saved Successfully")

# ==========================================
# END OF PROJECT
# ==========================================
