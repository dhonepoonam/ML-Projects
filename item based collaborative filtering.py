
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# 1. Dataset
data = {
    "Movie_A": [5, 5, 1, 4],
    "Movie_B": [4, 3, 2, 5],
    "Movie_C": [4, 4, 5, 3],
    "Movie_D": [2, 2, 5, 1]
}

ratings = pd.DataFrame(data, index=["U1", "U2", "U3", "U4"])

print("Movie Ratings:")
print(ratings)

# 2. Select Movie
target_movie = "Movie_A"

# 3. Calculate Movie Similarity
similarity = {}

for movie in ratings.columns:

    if movie != target_movie:

        a = ratings[target_movie].values
        b = ratings[movie].values

        score = np.dot(a, b) / (
            np.linalg.norm(a) * np.linalg.norm(b)
        )

        similarity[movie] = score

print("\nMovie Similarity:")
print(similarity)

# 4. Find Most Similar Movie
recommended_movie = max(similarity, key=similarity.get)

print("\nRecommended Movie:", recommended_movie)

# 5. Graph 1: Movie Ratings
ratings.mean().plot(kind="bar")

plt.title("Average Movie Ratings")
plt.ylabel("Rating")
plt.show()

# 6. Graph 2: Movie Similarity
plt.bar(similarity.keys(), similarity.values())

plt.title("Item-Based Movie Similarity")
plt.xlabel("Movies")
plt.ylabel("Similarity Score")
plt.show()
item based collaborative filtering.py