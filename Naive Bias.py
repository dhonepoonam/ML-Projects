
import matplotlib.pyplot as plt

# Dataset
total_emails = 100

spam = 40
not_spam = 60

free_spam = 30
free_not_spam = 6

# 1. Prior Probability
p_spam = spam / total_emails
p_not_spam = not_spam / total_emails

# 2. Likelihood
p_free_spam = free_spam / spam
p_free_not_spam = free_not_spam / not_spam

# 3. Evidence
free_total = free_spam + free_not_spam
p_free = free_total / total_emails

# 4. Bayes Theorem
p_spam_given_free = (p_free_spam * p_spam) / p_free
p_not_spam_given_free = (p_free_not_spam * p_not_spam) / p_free

# 5. Print Results
print("P(Spam) =", p_spam)
print("P(Not Spam) =", p_not_spam)

print("P(Free | Spam) =", p_free_spam)
print("P(Free | Not Spam) =", p_free_not_spam)

print("P(Free) =", p_free)

print("P(Spam | Free) =", p_spam_given_free)
print("P(Not Spam | Free) =", p_not_spam_given_free)

# 6. Final Prediction
if p_spam_given_free > p_not_spam_given_free:
    prediction = "Spam"
else:
    prediction = "Not Spam"

print("\nFinal Prediction:", prediction)

# 7. Graph Visualization

plt.figure(figsize=(15, 4))

# Graph 1: Spam vs Not Spam
plt.subplot(1, 3, 1)

categories = ["Spam", "Not Spam"]
counts = [spam, not_spam]

plt.bar(categories, counts)
plt.title("Email Classification")
plt.ylabel("Number of Emails")

for i, value in enumerate(counts):
    plt.text(i, value + 1, str(value), ha='center')

# Graph 2: Free word in emails
plt.subplot(1, 3, 2)

labels = ["Free in Spam", "Free in Not Spam"]
values = [free_spam, free_not_spam]

plt.bar(labels, values)
plt.title("Free Word Analysis")
plt.ylabel("Number of Emails")

for i, value in enumerate(values):
    plt.text(i, value + 0.5, str(value), ha='center')

plt.xticks(rotation=15)

# Graph 3: Final Prediction Probability
plt.subplot(1, 3, 3)

probabilities = [
    p_spam_given_free * 100,
    p_not_spam_given_free * 100
]

plt.pie(
    probabilities,
    labels=["Spam", "Not Spam"],
    autopct="%1.1f%%",
    startangle=90
)

plt.title("Spam Prediction Probability")

plt.tight_layout()
plt.show()
