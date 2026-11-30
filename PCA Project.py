
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# 1. Dataset
data = {
    'Experience': [2, 5, 8, 1, 10, 4, 7, 3, 9, 6],
    'Salary': [3, 7, 12, 2, 18, 6, 11, 4, 16, 9],
    'Projects': [4, 8, 12, 2, 15, 6, 10, 5, 14, 9],
    'Skills': [5, 7, 9, 3, 10, 6, 8, 4, 9, 7],
    'Working_Hours': [8, 9, 10, 7, 9, 8, 9, 7, 10, 8]
}

df = pd.DataFrame(data)

print("Original Data:")
print(df)

# 2. Standardization
scaler = StandardScaler()
scaled_data = scaler.fit_transform(df)

# 3. PCA Reduction
pca = PCA(n_components=2)
reduced_data = pca.fit_transform(scaled_data)

# 4. Reduced Dataset
new_df = pd.DataFrame(
    reduced_data,
    columns=['PC1', 'PC2']
)

print("\nReduced Data:")
print(new_df)

# 5. Variance
print("\nVariance:")
print(pca.explained_variance_ratio_)

# 6. Graph 1: Original vs Reduced
plt.figure(figsize=(8, 4))

plt.bar(['Original', 'Reduced'], [5, 2])
plt.title("Dimensionality Reduction")
plt.ylabel("Number of Features")

plt.show()

# 7. Graph 2: PCA Scatter Plot
plt.scatter(
    reduced_data[:, 0],
    reduced_data[:, 1]
)

plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.title("Employee Data using PCA")

plt.grid()
plt.show()
