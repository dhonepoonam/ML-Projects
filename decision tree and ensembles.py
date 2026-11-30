import pandas as pd
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor

# Dataset
data = {
    'Dust Level': [45, 65, 150, 35, 28, 80, 110, 55, 90, 40],
    'Smoke Level': [80, 110, 220, 65, 55, 140, 180, 95, 160, 70],
    'Traffic Level': [25, 35, 60, 20, 18, 40, 50, 30, 45, 22],
    'Temperature': [30, 32, 28, 31, 29, 33, 27, 30, 34, 28],
    'AQI': [110, 155, 280, 85, 70, 190, 240, 130, 210, 95]
}

df = pd.DataFrame(data)

X = df.drop('AQI', axis=1)
y = df['AQI']

# Decision Tree
dt = DecisionTreeRegressor()
dt.fit(X, y)
dt_pred = dt.predict(X)

# Random Forest
rf = RandomForestRegressor(n_estimators=10, random_state=42)
rf.fit(X, y)
rf_pred = rf.predict(X)

print("Decision Tree:", dt_pred)
print("Random Forest:", rf_pred)

# Graph 1: Decision Tree
plt.plot(y, label='Actual AQI', marker='o')
plt.plot(dt_pred, label='Decision Tree', marker='s')
plt.title("Decision Tree Prediction")
plt.legend()
plt.show()

# Graph 2: Random Forest
plt.plot(y, label='Actual AQI', marker='o')
plt.plot(rf_pred, label='Random Forest', marker='s')
plt.title("Random Forest Prediction")
plt.legend()
plt.show()

# Graph 3: Feature Importance
plt.bar(X.columns, rf.feature_importances_)
plt.title("Air Quality Factors")
plt.ylabel("Importance")
plt.show()