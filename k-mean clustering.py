import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

# Dataset
data = {
    'Website Visits': [2, 3, 4, 5, 15, 18, 20, 22, 25, 28],
    'Spending Amount': [100, 150, 200, 250, 1000, 1200, 1400, 1600, 1800, 2000]
}

df = pd.DataFrame(data)

# K-Means Model
model = KMeans(n_clusters=2, random_state=42, n_init=10)
df['Cluster'] = model.fit_predict(df)

# Prediction
print(df)

# Single Graph
plt.scatter(df['Website Visits'], df['Spending Amount'],
            c=df['Cluster'], cmap='viridis', s=100)

plt.scatter(model.cluster_centers_[:, 0],
            model.cluster_centers_[:, 1],
            color='red', marker='X', s=200, label='Centroids')

plt.title("Website Visitor Segmentation")
plt.xlabel("Website Visits")
plt.ylabel("Spending Amount")
plt.legend()
plt.grid()
plt.show()