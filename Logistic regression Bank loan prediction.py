
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression

# Dataset
data = pd.DataFrame({
    'Salary': [20000, 30000, 40000, 50000, 60000, 80000, 90000, 100000],
    'Age': [22, 25, 28, 30, 35, 40, 45, 50],
    'Credit_Score': [400, 450, 500, 550, 650, 700, 750, 800],
    'Loan': [0, 0, 0, 1, 1, 1, 1, 1]
})

# Features and Target
X = data[['Salary', 'Age', 'Credit_Score']]
y = data['Loan']

# Model
model = LogisticRegression()
model.fit(X, y)

# Prediction
pred = model.predict(X)

# Column Graph
plt.bar(range(len(pred)), pred,
        color=['red' if x == 0 else 'green' for x in pred])

plt.xticks(range(len(pred)), [f'C{i+1}' for i in range(len(pred))])
plt.yticks([0, 1], ['Rejected', 'Approved'])
plt.xlabel('Customers')
plt.ylabel('Loan Status')
plt.title('Bank Loan Prediction')
plt.show()

# New Customer
customer = pd.DataFrame([[60000, 30, 750]],
    columns=['Salary', 'Age', 'Credit_Score'])

result = model.predict(customer)

print("Loan Approved" if result[0] == 1 else "Loan Rejected")

