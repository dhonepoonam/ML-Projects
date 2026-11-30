import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import SGDRegressor
from sklearn.preprocessing import StandardScaler

# Dataset
data = {
    'House Size': [500, 600, 700, 800, 900, 1000, 1100, 1200],
    'Bedrooms': [1, 2, 2, 3, 3, 3, 4, 4],
    'Price': [15, 20, 25, 30, 35, 40, 45, 50]
}

df = pd.DataFrame(data)

X = df[['House Size', 'Bedrooms']]
y = df['Price']

# Scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Gradient Descent
model = SGDRegressor(max_iter=1000, learning_rate='constant',
                     eta0=0.01, random_state=42)
model.fit(X_scaled, y)

prediction = model.predict(X_scaled)

print("Predicted Prices:", prediction.round(2))

# Single Graph
plt.plot(y.values, marker='o', label='Actual Price')
plt.plot(prediction, marker='s', label='Predicted Price')

plt.title("House Price Prediction using Gradient Descent")
plt.xlabel("House Number")
plt.ylabel("Price (Lakhs)")
plt.legend()
plt.grid()
plt.show()