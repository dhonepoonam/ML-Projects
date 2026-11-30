import pandas as pd
import matplotlib.pyplot as plt
from sklearn.neighbors import KNeighborsClassifier

# Dataset
data = {
    'Study Hours': [2, 3, 4, 5, 6, 7, 8, 1, 2, 9],
    'Attendance': [40, 50, 60, 70, 80, 85, 90, 30, 45, 95],
    'Previous Marks': [30, 35, 45, 55, 65, 75, 85, 25, 40, 95],
    'Result': ['Fail', 'Fail', 'Fail', 'Pass', 'Pass',
               'Pass', 'Pass', 'Fail', 'Fail', 'Pass']
}

df = pd.DataFrame(data)

X = df[['Study Hours', 'Attendance', 'Previous Marks']]
y = df['Result']

# KNN Model
model = KNeighborsClassifier(n_neighbors=3)
model.fit(X, y)

prediction = model.predict(X)

print("Predicted Results:", prediction)

# Graph
plt.plot(y.values, marker='o', label='Actual Result')
plt.plot(prediction, marker='s', label='Predicted Result')

plt.title("Student Performance Prediction using KNN")
plt.xlabel("Student Number")
plt.ylabel("Result")
plt.legend()
plt.grid()
plt.show()