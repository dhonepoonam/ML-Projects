
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# 1. Dataset
data = {
    "Movie_A": [5, 5, 1, 4],
    "Movie_B": [4, 3, 2, 5],
    "Movie_C": [np.nan, 4, 5, np.nan],
    "Movie_D": [2, 2, 5, 1]
}

ratings = pd.DataFrame(data, index=["U1", "U2", "U3", "U4"])

print(ratings)

# 2. Target User
target = "U1"
movie = "Movie_C"

# 3. Calculate Similarity
similarity = {}

for user in ratings.index:
    if user != target and pd.notna(ratings.loc[user, movie]):

        common = ratings.loc[target].notna() & ratings.loc[user].notna()

        a = ratings.loc[target, common]
        b = ratings.loc[user, common]

        similarity[user] = np.dot(a, b) / (
            np.linalg.norm(a) * np.linalg.norm(b)
        )

print("\nSimilar Users:", similarity)

# 4. Predict Rating
total = 0
weight = 0

for user, sim in similarity.items():
    total += sim * ratings.loc[user, movie]
    weight += sim

prediction = total / weight

print("\nPredicted Rating:", round(prediction, 2))

# 5. Recommendation
if prediction >= 4:
    print("Recommend Movie_C")
else:
    print("Not Recommended")

# 6. Graph
plt.figure(figsize=(10, 4))

plt.subplot(1, 2, 1)
ratings.T.plot(kind="bar", ax=plt.gca())
plt.title("Movie Ratings")
plt.ylabel("Rating")

plt.subplot(1, 2, 2)
plt.bar(similarity.keys(), similarity.values())
plt.title("User Similarity")
plt.ylabel("Similarity Score")

plt.tight_layout()
plt.show()
